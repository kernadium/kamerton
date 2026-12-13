"""Shared fail-fast interrupt handling, early-stop summaries, and stopped-log records."""

from __future__ import annotations

import json
import signal
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, cast

from . import command_supervisor, execution_resources

if TYPE_CHECKING:
    from .gate_registry import QualityComponent

STOPPED_FAIL_FAST = "stopped_fail_fast"
_INTERRUPTS = (signal.SIGINT, signal.SIGTERM)
_EARLY_STOP_SINK = threading.local()
_FAIL_FAST_STATE = threading.local()


def is_active() -> bool:
    """Whether an enclosing fail-fast scope is active on this thread."""
    return bool(getattr(_FAIL_FAST_STATE, "active", False))


@contextmanager
def fail_fast_scope(active: bool) -> Iterator[None]:
    """Bind thread-local fail-fast mode across fixed-arity ordinary capture seams."""
    previous = is_active()
    _FAIL_FAST_STATE.active = active
    try:
        yield
    finally:
        _FAIL_FAST_STATE.active = previous


@contextmanager
def ending_commands_on_interrupt(
    active: bool, *, on_interrupt: Callable[[], None] | None = None
) -> Iterator[None]:
    """While active on the main thread, SIGINT/SIGTERM stops every supervised command tree."""
    if not active or threading.current_thread() is not threading.main_thread():
        yield
        return

    def end_commands(number: int, _frame: FrameType | None) -> None:
        if on_interrupt is not None:
            on_interrupt()
        execution_resources.end_supervised_commands()
        if number == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(command_supervisor.SIGNAL_EXIT_BASE + number)

    previous = {number: signal.signal(number, end_commands) for number in _INTERRUPTS}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def early_stop_document(stopped_after: str, rows_not_run: int) -> dict[str, object]:
    """Structured early-stop summary shared across reports, envelopes, and stderr lines."""
    return {
        "stopped_after": stopped_after,
        "rows_not_run": rows_not_run,
        "summary": f"stopped early after {stopped_after}; {rows_not_run} rows not run",
    }


@contextmanager
def capturing_early_stop() -> Iterator[list[Mapping[str, object]]]:
    """Collect any early-stop summary reported by nested checks on this thread."""
    previous = getattr(_EARLY_STOP_SINK, "sink", None)
    captured: list[Mapping[str, object]] = []
    _EARLY_STOP_SINK.sink = captured
    try:
        yield captured
    finally:
        _EARLY_STOP_SINK.sink = previous


def publish_early_stop(summary: Mapping[str, object]) -> None:
    """Forward an early-stop summary to any enclosing capture sink on this thread."""
    sink = cast(list[Mapping[str, object]] | None, getattr(_EARLY_STOP_SINK, "sink", None))
    if sink is not None:
        sink.append(summary)


def component_row_count(components: Sequence[QualityComponent], *, pre_push: bool = False) -> int:
    """Total number of registered gate command rows across the given components."""
    return sum(
        len(commands) + (len(component.pre_push_gates.get(gate, ())) if pre_push else 0)
        for component in components
        for gate, commands in component.gates.items()
    )


def summarize_observed_gate_rows(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object] | None:
    """Summarize causal failing row and unrun count from ordered observed gate rows."""
    not_run = sum(1 for item in rows if item.get("disposition") == STOPPED_FAIL_FAST)
    if not not_run:
        return None
    first_failed = next(
        (
            f"{item['component_id']}:{item['gate_id']}:{item['command_index']}"
            for item in rows
            if item.get("disposition") != STOPPED_FAIL_FAST and not _is_successful_row(item)
        ),
        "ordinary_gates",
    )
    return early_stop_document(first_failed, not_run)


def write_stopped_ordinary_log(
    output: Path, components: Sequence[QualityComponent], *, pre_push: bool = False
) -> int:
    """Record every skipped ordinary row when --fail-fast stops after a collector failure."""
    count = 0
    with output.open("x", encoding="utf-8") as stream:
        for component in components:
            for gate in sorted(component.gates):
                commands = (
                    (*component.gates[gate], *component.pre_push_gates.get(gate, ()))
                    if pre_push and component.pre_push_gates
                    else component.gates[gate]
                )
                for index, argv in enumerate(commands):
                    document = {
                        "component_id": component.component_id,
                        "gate_id": gate,
                        "command_index": index,
                        "argv": list(argv),
                        "expected_exit": 0,
                        "status": "unavailable",
                        "disposition": STOPPED_FAIL_FAST,
                    }
                    stream.write(json.dumps(document, sort_keys=True) + "\n")
                    count += 1
    return count


def read_early_stop(report_path: Path) -> Mapping[str, object] | None:
    """Return the top-level early-stop payload from a verification report, if present."""
    if not report_path.is_file():
        return None
    try:
        document = json.loads(report_path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(document, dict) or not document.get("stopped_early"):
        return None
    payload = document.get("fail_fast")
    if isinstance(payload, dict) and isinstance(payload.get("summary"), str):
        return payload
    summary = document.get("summary")
    return {"summary": summary} if isinstance(summary, str) else None


def first_failed_ordinary_row(log: Path) -> tuple[str | None, int]:
    """Read an ordinary.jsonl log; return (first_failed_row_label, stopped_fail_fast_count)."""
    if not log.is_file():
        return None, 0
    first_failed: str | None = None
    stopped_count = 0
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("disposition") == STOPPED_FAIL_FAST:
            stopped_count += 1
            continue
        if first_failed is None and not _is_successful_row(row):
            first_failed = (
                f"{row.get('component_id')}:{row.get('gate_id')}:{row.get('command_index')}"
            )
    return first_failed, stopped_count


def first_failed_coverage_row(
    observations: Sequence[Mapping[str, object]],
) -> tuple[str | None, int]:
    """Inspect coverage command observations; return (first_failed_id, stopped_count)."""
    first_failed: str | None = None
    stopped_count = 0
    for row in observations:
        if row.get("disposition") == STOPPED_FAIL_FAST:
            stopped_count += 1
            continue
        if first_failed is None and (
            row.get("status") == "failed"
            or (
                isinstance(row.get("observed_exit"), int)
                and row.get("observed_exit") != row.get("expected_exit", 0)
            )
        ):
            first_failed = f"coverage:{row.get('id')}"
    return first_failed, stopped_count


def _is_successful_row(row: Mapping[str, object]) -> bool:
    if row.get("observed_exit") == 0 or row.get("disposition") == "skipped_no_gpu":
        return True
    return (
        row.get("disposition") == "reused_successful_coverage"
        and row.get("coverage_observed_exit") == 0
    )
