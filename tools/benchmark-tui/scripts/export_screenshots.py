"""Export the design note's screenshots from the TUI driven by recorded harness output.

Run from the repository root with Textual importable (no harness process starts); the tests
folder on the path supplies the recorded transport the tests use:

    PYTHONPATH=tools/benchmark-tui/src:tools/benchmark-tui/tests taskset -c 16-31 \
        .venv/bin/python -B tools/benchmark-tui/scripts/export_screenshots.py

The screens show the recorded fixtures under tools/benchmark-tui/tests/fixtures/; the results
screen shows the assembled report whose identities say "fixture", not a measurement.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from kamerton_benchmark_tui.textual_frontend.app import BenchmarkApp
from kamerton_benchmark_tui.textual_frontend.dialogs import AppendJobDialog
from recorded_harness import (
    RecordedStream,
    RecordedTransport,
    fixture_lines,
    recorded_client,
    wait_until,
)
from textual.pilot import Pilot
from textual.widgets import Button, Input

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
OUTPUT = REPOSITORY_ROOT / "build/tui-screenshots"
# The plan the recorded preview fixture was produced from (tests/fixtures/manifest.json).
RECORDED_PLAN = "tools/benchmark-tui/tests/plans/dotnet-educational-forward.json"
# derived: wide enough for the results columns without wrapping, short enough for a page.
SIZE = (140, 38)
type Steps = Callable[[Pilot[None], BenchmarkApp], Awaitable[None]]


async def nothing(_pilot: Pilot[None], _app: BenchmarkApp) -> None:
    return None


async def show_running(pilot: Pilot[None], _app: BenchmarkApp) -> None:
    await pilot.press("2")


async def show_results(pilot: Pilot[None], app: BenchmarkApp) -> None:
    await pilot.press("3", "r")
    await wait_until(pilot, lambda: app.results_summary is not None, "results load")


async def show_readiness(pilot: Pilot[None], _app: BenchmarkApp) -> None:
    await pilot.press("4")


async def preview_plan(pilot: Pilot[None], app: BenchmarkApp) -> None:
    await pilot.press("a")
    dialog = app.screen
    assert isinstance(dialog, AppendJobDialog)
    dialog.query_one("#plan-path", Input).value = RECORDED_PLAN
    await pilot.press("enter")
    await wait_until(
        pilot, lambda: not dialog.query_one("#append", Button).disabled, "the preview loads"
    )


async def confirm_stop(pilot: Pilot[None], _app: BenchmarkApp) -> None:
    await pilot.press("s")


SCREENS: tuple[tuple[str, str, str, Steps], ...] = (
    ("queue", "queue-list-running.json", "watch-running.jsonl", nothing),
    ("queue-finished", "queue-list-finished.json", "watch-finished.jsonl", nothing),
    ("running", "queue-list-running.json", "watch-running.jsonl", show_running),
    ("stop-confirmation", "queue-list-running.json", "watch-running.jsonl", confirm_stop),
    ("append-preview", "queue-list-three-queued.json", "watch-three-queued.jsonl", preview_plan),
    ("results", "queue-list-finished.json", "watch-finished.jsonl", show_results),
    ("readiness", "queue-list-three-queued.json", "watch-three-queued.jsonl", show_readiness),
)


async def export(
    name: str,
    queue_fixture: str,
    watch_fixture: str,
    steps: Steps,
    *,
    size: tuple[int, int] = SIZE,
) -> Path:
    responses = {
        ("queue", "list"): queue_fixture,
        ("plan",): "plan-educational.json",
        ("report",): "report-assembled.json",
    }
    transport = RecordedTransport(responses, [RecordedStream(fixture_lines(watch_fixture))])
    app = BenchmarkApp(recorded_client(transport))
    async with app.run_test(size=size) as pilot:
        await wait_until(
            pilot,
            lambda: app.queue_snapshot is not None and app.stream_state == "live",
            "the queue and the stream are loaded",
        )
        await steps(pilot, app)
        await pilot.pause()
        svg = app.export_screenshot(title=f"Kamerton benchmark TUI: {name} (recorded fixtures)")
    path = OUTPUT / f"{name}.svg"
    # Rich's SVG template leaves whitespace-only lines between elements; text sits in <text>.
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")
    return path


async def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, queue_fixture, watch_fixture, steps in SCREENS:
        path = await export(name, queue_fixture, watch_fixture, steps)
        print(f"{path.relative_to(REPOSITORY_ROOT)}: {path.stat().st_size} bytes")
    for name, queue_fixture, watch_fixture, steps in (SCREENS[0], SCREENS[5]):
        path = await export(name + "-narrow", queue_fixture, watch_fixture, steps, size=(80, 24))
        print(f"{path.relative_to(REPOSITORY_ROOT)}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    asyncio.run(main())
