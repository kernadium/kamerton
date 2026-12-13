"""Running, results and readiness views, and the event stream's life cycle, under the pilot."""

from __future__ import annotations

import json

import pytest
from kamerton_benchmark_tui.textual_frontend.app import BenchmarkApp
from kamerton_benchmark_tui.textual_frontend.charts import BarChartView
from kamerton_benchmark_tui.textual_frontend.dialogs import ConfirmDialog
from recorded_harness import (
    RecordedStream,
    RecordedTransport,
    fixture_lines,
    recorded_client,
    run,
    snapshot_lines,
    wait_until,
)
from textual.pilot import Pilot
from textual.widgets import DataTable, Static

pytestmark = pytest.mark.timing

SIZE = (150, 45)
FOLLOW = "watch-follow-lifecycle.jsonl"


def view_app(
    queue_fixture: str, streams: list[RecordedStream], **responses: str
) -> tuple[BenchmarkApp, RecordedTransport]:
    recorded = {tuple(words.split("_")): name for words, name in responses.items()}
    recorded["queue", "list"] = queue_fixture
    transport = RecordedTransport(recorded, streams)
    return BenchmarkApp(recorded_client(transport)), transport


async def live(pilot: Pilot[None], app: BenchmarkApp) -> None:
    await wait_until(
        pilot,
        lambda: app.queue_snapshot is not None and app.stream_state == "live",
        "the queue and the stream are loaded",
    )


def cell_texts(table: DataTable[object], row: int) -> list[str]:
    return [str(cell) for cell in table.get_row_at(row)]


def test_should_show_the_running_cell_and_its_runner_when_a_runner_holds_the_lock() -> None:
    # Given:
    stream = RecordedStream(fixture_lines("watch-running.jsonl"))
    app, _transport = view_app("queue-list-running.json", [stream])

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await live(pilot, app)

            # When:
            await pilot.press("2")
            await pilot.pause()

            # Then:
            table = app.query_one("#running-table", DataTable)
            assert table.row_count == 1
            row = cell_texts(table, 0)
            assert row[0] == "● running"
            assert row[3] == "dotnet-educational-forward"
            assert row[4] == "0 of 1"
            assert row[5] == "holds the lock"

    run(scenario)


def test_should_show_no_runner_when_the_attempt_is_interrupted() -> None:
    # Given:
    stream = RecordedStream(fixture_lines("watch-interrupted.jsonl"))
    app, _transport = view_app("queue-list-interrupted.json", [stream])

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await live(pilot, app)

            # When:
            await pilot.press("2")
            await pilot.pause()

            # Then:
            row = cell_texts(app.query_one("#running-table", DataTable), 0)
            assert row[0] == "◐ interrupted"
            assert row[5] == "no runner"
            assert row[6] == "requested"

    run(scenario)


def test_should_list_verdicts_before_numbers_when_results_are_loaded() -> None:
    # Given:
    stream = RecordedStream(fixture_lines("watch-finished.jsonl"))
    app, _transport = view_app("queue-list-finished.json", [stream], report="report-assembled.json")

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await live(pilot, app)

            # When:
            await pilot.press("3", "r")
            await wait_until(pilot, lambda: app.results_summary is not None, "results load")
            await pilot.pause()

            # Then:
            table = app.query_one("#results-table", DataTable)
            assert table.row_count == len(("not met", "repeatable", "mismatched"))
            first = cell_texts(table, 0)
            assert first[:5] == [
                "fixture-train-precision-not-met",
                "unqualified",
                "not assessed",
                "not met · 0.113 vs 0.10",
                "not verified",
            ]
            assert first[-1] == "2.65 s"
            headline = str(app.query_one("#results-headline", Static).content)
            assert "measurement claim: none · not publishable" in headline
            detail = str(app.query_one("#result-detail", Static).content)
            assert "precision not satisfied" in detail
            chart = app.query_one(BarChartView)
            assert chart.display
            assert "median 2.65 s" in str(chart.content)

    run(scenario)


def test_should_say_no_result_exists_when_the_harness_has_no_complete_bundle() -> None:
    # Given:
    stream = RecordedStream(fixture_lines("watch-three-queued.jsonl"))
    app, _transport = view_app(
        "queue-list-three-queued.json", [stream], report="error-results-empty.json"
    )

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await live(pilot, app)

            # When:
            await pilot.press("3", "r")
            await wait_until(
                pilot,
                lambda: (
                    "No complete result bundle yet."
                    in str(app.query_one("#results-headline", Static).content)
                ),
                "the empty result is reported",
            )

            # Then:
            assert app.results_summary is None

    run(scenario)


def test_should_ask_before_verifying_bundles_when_a_runner_holds_the_lock() -> None:
    # Given:
    stream = RecordedStream(fixture_lines("watch-running.jsonl"))
    app, transport = view_app("queue-list-running.json", [stream], report="report-assembled.json")

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await live(pilot, app)

            # When:
            await pilot.press("3", "r")
            asked = isinstance(app.screen, ConfirmDialog)
            await pilot.press("n")
            await pilot.pause()

            # Then:
            assert asked
            assert transport.calls_for("report") == []

    run(scenario)


def test_should_show_each_readiness_warning_with_units_when_the_stream_observes_it() -> None:
    # Given:
    stream = RecordedStream(fixture_lines("watch-three-queued.jsonl"))
    app, _transport = view_app("queue-list-three-queued.json", [stream])

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await live(pilot, app)

            # When:
            await pilot.press("4")
            await pilot.pause()

            # Then:
            warnings = app.query_one("#warnings-table", DataTable)
            severities = [cell_texts(warnings, row)[0] for row in range(warnings.row_count)]
            recorded = json.loads(fixture_lines("watch-three-queued.jsonl")[-1])["readiness"]
            assert severities == [row["severity"] for row in recorded["warnings"]]
            detail = str(app.query_one("#warning-detail", Static).content)
            assert recorded["warnings"][0]["source"] in detail
            banner = str(app.query_one("#readiness-banner", Static).content)
            expected = "readiness warning" if "warning" in severities else "Ready:"
            assert expected in banner
            assert "not a fitness verdict" in banner

    run(scenario)


def test_should_report_the_harness_error_and_allow_reconnecting_when_the_stream_ends() -> None:
    # Given:
    error_output = (
        b"command=watch\nstatus=error\nerror=BENCH_QUEUE_SCHEMA: unsupported queue state\n"
    )
    ended = RecordedStream(fixture_lines("watch-three-queued.jsonl"), stays_open=False)
    ended.end(exit_status=1, standard_error=error_output)
    reconnected = RecordedStream(fixture_lines("watch-three-queued.jsonl"))
    app, transport = view_app("queue-list-three-queued.json", [ended, reconnected])

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await wait_until(pilot, lambda: app.stream_state == "ended", "the stream ends")
            ended_message = app.activity_entries[-1]

            # When:
            await pilot.press("w")
            await wait_until(pilot, lambda: app.stream_state == "live", "the stream reconnects")

            # Then:
            assert "exit 1" in ended_message
            assert "BENCH_QUEUE_SCHEMA: unsupported queue state" in ended_message
            assert len(transport.calls_for("watch")) == len((ended, reconnected))

    run(scenario)


def test_should_end_the_stream_when_an_event_has_an_unknown_version() -> None:
    # Given:
    lines = fixture_lines("watch-three-queued.jsonl")
    first = json.loads(lines[0])
    first["schema"] = "kamerton.benchmark-event/v3"
    stream = RecordedStream([json.dumps(first) + "\n", *lines[1:]])
    app, _transport = view_app("queue-list-three-queued.json", [stream])

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            # When:
            await wait_until(pilot, lambda: app.stream_state == "ended", "the stream ends")

            # Then:
            assert "unreadable stream" in app.activity_entries[-1]
            assert stream.closed

    run(scenario)


def _snapshot_revision(chunk: list[str]) -> int | None:
    for line in chunk:
        event = json.loads(line)
        if event.get("kind") == "queue_revised":
            revision = event.get("revision")
            return revision if isinstance(revision, int) else None
    return None


def _snapshot_states(chunk: list[str]) -> tuple[str, ...]:
    return tuple(
        str(event.get("execution_state"))
        for line in chunk
        if (event := json.loads(line)).get("kind") == "running_attempt"
    )


def test_should_reload_the_queue_only_when_the_stream_reports_a_new_revision() -> None:
    # Given: two snapshots sharing the stop-requested revision (running then interrupted) and later.
    snapshots = snapshot_lines(FOLLOW)
    stop_requested_revision = 8
    running_same_rev = next(
        snapshot
        for snapshot in snapshots
        if _snapshot_revision(snapshot) == stop_requested_revision
        and "running" in _snapshot_states(snapshot)
    )
    interrupted_same_rev = next(
        snapshot
        for snapshot in snapshots
        if _snapshot_revision(snapshot) == stop_requested_revision
        and "interrupted" in _snapshot_states(snapshot)
    )
    later_revision = next(
        snapshot
        for snapshot in snapshots
        if (revision := _snapshot_revision(snapshot)) is not None
        and revision > stop_requested_revision
    )
    stream = RecordedStream(running_same_rev)
    app, transport = view_app("queue-list-stop-requested.json", [stream])

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await live(pilot, app)
            reloads = len(transport.calls_for("queue", "list"))

            # When:
            stream.push(interrupted_same_rev)
            await wait_until(
                pilot,
                lambda: (
                    app.watch_snapshot is not None
                    and app.watch_snapshot.running[0].execution_state == "interrupted"
                ),
                "the same-revision snapshot arrives",
            )
            same_revision_reloads = len(transport.calls_for("queue", "list"))
            stream.push(later_revision)
            await wait_until(
                pilot,
                lambda: len(transport.calls_for("queue", "list")) > reloads,
                "a new revision reloads the queue",
            )

            # Then:
            assert reloads == 1
            assert same_revision_reloads == reloads

    run(scenario)
