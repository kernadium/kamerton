"""Per-command wall-clock timing capture for coverage execution."""

from __future__ import annotations

import contextvars
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_TIMING_SINK: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "kamerton_coverage_command_timings", default=None
)


class TimedFailureError(Exception):
    """Carry the elapsed launch wall time alongside an underlying command exception."""

    def __init__(self, original: Exception, elapsed_seconds: float) -> None:
        super().__init__(str(original))
        self.original = original
        self.elapsed_seconds = elapsed_seconds


@contextmanager
def capturing_command_timings() -> Iterator[dict[str, float]]:
    """Capture per-command wall-clock seconds for coverage commands in this context."""
    captured: dict[str, float] = {}
    token = _TIMING_SINK.set(captured)
    try:
        yield captured
    finally:
        _TIMING_SINK.reset(token)


def record_command_timing(state: object, command_id: str, elapsed_seconds: float | None) -> None:
    """Store one command's wall-clock duration on the run state and any active timing sink."""
    if elapsed_seconds is None:
        return
    timings = getattr(state, "command_timings", None)
    if isinstance(timings, dict):
        timings[command_id] = elapsed_seconds
    sink = _TIMING_SINK.get()
    if sink is not None:
        sink[command_id] = elapsed_seconds


def measure_launch[ResultT](
    invoke: Callable[[], ResultT],
    *,
    passthrough: tuple[type[BaseException], ...] = (),
    on_stopped: Callable[[BaseException, float], BaseException] | None = None,
) -> tuple[ResultT, float]:
    """Measure one command launch, preserving cancellation and timing failed launches."""
    began = time.monotonic()
    try:
        return invoke(), time.monotonic() - began
    except BaseException as error:
        elapsed = time.monotonic() - began
        if on_stopped is not None:
            mapped = on_stopped(error, elapsed)
            if mapped is not error:
                raise mapped from None
        if isinstance(error, passthrough) or not isinstance(error, Exception):
            raise
        raise TimedFailureError(error, elapsed) from error
