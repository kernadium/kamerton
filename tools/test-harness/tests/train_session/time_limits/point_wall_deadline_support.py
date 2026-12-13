"""Controlled deadline clock and command-reach hooks for point wall-time tests."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import pytest
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.supervision import worker as worker_module

WATCHDOG_LIMIT_SECONDS = 30
BOUNDARY_LIMIT_SECONDS = 30
_CLOCK_ADVANCE_SECONDS = 60.0
_CLOCK_ADVANCE_NS = 60_000_000_000
BOUNDARY_ADVANCE_NS = 40_000_000_000
_WORKER_SERVE_MIN_ARGV = 4


class ObservableCollector(Protocol):
    def _observe(self, stage: str, ordinal: int, counts: JsonObject) -> JsonObject | None: ...


def install_controlled_deadline_clock(
    monkeypatch: pytest.MonkeyPatch,
    reached_marker: Path,
    *,
    extra_offset_ns: dict[str, int] | None = None,
) -> None:
    """Advance both worker and controller clocks once the engine reaches RUN or FINISH."""
    orig_perf = time.perf_counter_ns
    monkeypatch.setattr(
        time,
        "perf_counter_ns",
        lambda: (
            orig_perf()
            + (extra_offset_ns["ns"] if extra_offset_ns is not None else 0)
            + (_CLOCK_ADVANCE_NS if reached_marker.exists() else 0)
        ),
    )
    orig_popen = cast(Callable[..., subprocess.Popen[bytes]], subprocess.Popen)
    adv = _CLOCK_ADVANCE_SECONDS
    bootstrap = (
        "import pathlib, runpy, sys, time; "
        f"_reached = pathlib.Path({str(reached_marker)!r}); "
        "_orig = time.monotonic; "
        f"time.monotonic = lambda: _orig() + ({adv!r} if _reached.exists() else 0.0); "
        "sys.argv = sys.argv[1:]; "
        "runpy.run_module('kamerton_benchmark.supervision.worker', run_name='__main__')"
    )

    def popen_with_clock(argv: object, *args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        if (
            isinstance(argv, list)
            and len(argv) >= _WORKER_SERVE_MIN_ARGV
            and argv[1] == "-m"
            and argv[2] == worker_module._MODULE_NAME
        ):
            wrapped = [argv[0], "-c", bootstrap, worker_module._MODULE_NAME, *argv[3:]]
            return orig_popen(wrapped, *args, **kwargs)
        return orig_popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen_with_clock)


def engine_reach_and_wait_hook(
    indent: str,
    delay_phase: str,
    arm_marker: Path,
    reached_marker: Path,
    anchor: str,
) -> str:
    tmp_marker = reached_marker.with_suffix(".tmp")
    return (
        f"{indent}if Path({str(arm_marker)!r}).exists():\n"
        f"{indent}    _tmp = Path({str(tmp_marker)!r})\n"
        f"{indent}    _tmp.write_text({delay_phase!r}, encoding='utf-8')\n"
        f"{indent}    _tmp.replace(Path({str(reached_marker)!r}))\n"
        f"{indent}    time.sleep({WATCHDOG_LIMIT_SECONDS})\n"
        f"{anchor}"
    )


def arm_marker_after_start_zero(
    monkeypatch: pytest.MonkeyPatch, collector_cls: type[ObservableCollector], arm_marker: Path
) -> None:
    orig_observe = collector_cls._observe

    def wrapped(
        self: ObservableCollector, stage: str, ordinal: int, counts: JsonObject
    ) -> JsonObject | None:
        result = orig_observe(self, stage, ordinal, counts)
        if stage == "score" and ordinal == 0 and result is not None:
            arm_marker.write_text("arm", encoding="utf-8")
        elif result is None:
            arm_marker.unlink(missing_ok=True)
        return result

    monkeypatch.setattr(collector_cls, "_observe", wrapped)


def advance_clock_after_start(
    monkeypatch: pytest.MonkeyPatch,
    collector_cls: type[ObservableCollector],
    expire_after_ordinal: int,
) -> None:
    orig_perf = time.perf_counter_ns
    clock_offset = {"ns": 0}
    orig_observe = collector_cls._observe

    def wrapped(
        self: ObservableCollector, stage: str, ordinal: int, counts: JsonObject
    ) -> JsonObject | None:
        result = orig_observe(self, stage, ordinal, counts)
        if stage == "score" and ordinal == expire_after_ordinal and result is not None:
            clock_offset["ns"] += BOUNDARY_ADVANCE_NS
        return result

    monkeypatch.setattr(time, "perf_counter_ns", lambda: orig_perf() + clock_offset["ns"])
    monkeypatch.setattr(collector_cls, "_observe", wrapped)
