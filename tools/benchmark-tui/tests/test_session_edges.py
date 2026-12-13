"""Selection and stream edge cases must never leave stale results looking current."""

from __future__ import annotations

from dataclasses import replace

import pytest
from kamerton_benchmark_tui.machine_interface.events import WatchSnapshotAssembler
from kamerton_benchmark_tui.machine_interface.fields import HarnessProtocolError
from kamerton_benchmark_tui.textual_frontend.app import BenchmarkApp
from kamerton_benchmark_tui.textual_frontend.dialogs import AppendJobDialog, ConfirmDialog
from recorded_harness import (
    RecordedStream,
    RecordedTransport,
    fixture_lines,
    recorded_client,
    run,
    wait_until,
)
from textual.widgets import DataTable, Select, Static

pytestmark = pytest.mark.timing


def test_should_refuse_truncation_when_the_stream_ends_inside_a_snapshot() -> None:
    # Given: one real frame with its readiness boundary missing.
    assembler = WatchSnapshotAssembler()
    lines = fixture_lines("watch-running.jsonl")[:-1]
    for line in lines:
        assert assembler.feed(line) is None

    # When: the stream reports a clean process exit.
    with pytest.raises(HarnessProtocolError, match="incomplete snapshot"):
        assembler.finish()

    # Then: the partial state has not been published.
    assert assembler.feed(fixture_lines("watch-running.jsonl")[-1]) is not None


def test_should_scope_the_command_to_the_selected_job_when_another_job_is_chosen() -> None:
    # Given: multiple queued jobs and a report transport that returns no complete results.
    transport = RecordedTransport(
        {("queue", "list"): "queue-list-finished.json", ("report",): "error-results-empty.json"},
        [RecordedStream(fixture_lines("watch-finished.jsonl"))],
    )
    app = BenchmarkApp(recorded_client(transport))

    async def scenario() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            await wait_until(pilot, lambda: bool(app.rows), "queue loaded")
            selector = app.query_one("#results-job", Select)
            chosen = app.rows[-1].job_id

            # When: results are requested for a job other than the initial selection.
            await pilot.press("3")
            selector.value = chosen
            await pilot.pause()
            await pilot.press("r")
            await wait_until(pilot, lambda: bool(transport.calls_for("report")), "report request")

            # Then: exactly that job is sent, and there is no implicit all-jobs report.
            assert transport.calls_for("report")[0][:3] == ["report", "--job-id", chosen]

    run(scenario)


def test_should_clear_the_old_report_when_the_job_selection_changes() -> None:
    # Given: a loaded synthetic report for the first job.
    transport = RecordedTransport(
        {("queue", "list"): "queue-list-finished.json", ("report",): "report-assembled.json"},
        [RecordedStream(fixture_lines("watch-finished.jsonl"))],
    )
    app = BenchmarkApp(recorded_client(transport))

    async def scenario() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            await wait_until(pilot, lambda: bool(app.rows), "queue loaded")
            await pilot.press("3", "r")
            await wait_until(pilot, lambda: app.results_summary is not None, "report loaded")

            # When: another job is selected without loading its report.
            app.query_one("#results-job", Select).value = app.rows[-1].job_id
            await pilot.pause()

            # Then: neither the old numbers nor their old summary remain current.
            assert app.results_summary is None
            assert app.query_one("#results-table", DataTable).row_count == 0
            assert "Press r" in str(app.query_one("#results-headline", Static).content)

    run(scenario)


def test_should_keep_append_inside_the_viewport_when_the_terminal_is_narrow() -> None:
    # Given: an ordinary 80-column terminal, with the queue loaded.
    transport = RecordedTransport(
        {("queue", "list"): "queue-list-three-queued.json"},
        [RecordedStream(fixture_lines("watch-three-queued.jsonl"))],
    )
    app = BenchmarkApp(recorded_client(transport))

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            await wait_until(pilot, lambda: bool(app.rows), "queue loaded")

            # When: the wide append dialog opens.
            await pilot.press("a")
            assert isinstance(app.screen, AppendJobDialog)
            dialog = app.screen.query_one(".dialog")
            await pilot.pause()

            # Then: the dialog is bounded by the screen and remains dismissible.
            assert dialog.region.right <= app.size.width
            assert dialog.region.bottom <= app.size.height
            await pilot.press("escape")
            assert not isinstance(app.screen, AppendJobDialog)

    run(scenario)


def test_should_show_stream_ended_when_the_last_snapshot_is_truncated() -> None:
    # Given: a producer that exits before completing its first snapshot.
    lines = fixture_lines("watch-running.jsonl")[:-1]
    stream = RecordedStream(lines, stays_open=False)
    transport = RecordedTransport({("queue", "list"): "queue-list-running.json"}, [stream])
    app = BenchmarkApp(recorded_client(transport))

    async def scenario() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            # When: the application sees the successful but incomplete EOF.
            await wait_until(pilot, lambda: app.stream_state == "ended", "stream ends")

            # Then: partial running state was never applied, and the refusal is visible.
            assert app.watch_snapshot is None
            assert "incomplete snapshot" in " ".join(app.activity_entries)
            assert stream.closed

    run(scenario)


def test_should_keep_both_rows_selectable_when_one_attempt_has_multiple_claimed_cells() -> None:
    # Given: the interface shape of a multi-cell attempt; claimed cells stay listed as running.
    transport = RecordedTransport(
        {("queue", "list"): "queue-list-running.json"},
        [RecordedStream(fixture_lines("watch-running.jsonl"))],
    )
    app = BenchmarkApp(recorded_client(transport))

    async def scenario() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            await wait_until(
                pilot, lambda: app.watch_snapshot is not None and bool(app.rows), "loaded"
            )
            queue, watch = app.queue_snapshot, app.watch_snapshot
            assert queue is not None and watch is not None
            job = queue.jobs[0]
            second_cell = replace(job.cells[0], cell_id="second-claimed-cell")
            app.queue_snapshot = replace(
                queue, jobs=(replace(job, cells=(*job.cells, second_cell)),)
            )

            # When: the watch snapshot describes both claimed cells of that one job.
            second = replace(watch.running[0], cell_id=second_cell.cell_id)
            app.apply_watch_snapshot(replace(watch, running=(*watch.running, second)))
            await pilot.press("2", "down")
            selected = app.selected_job()
            await pilot.press("s")

            # Then: row keys do not collide, and cancelling still targets the job, not a cell key.
            assert app.query_one("#running-table", DataTable).row_count == len(job.cells) + 1
            assert isinstance(app.screen, ConfirmDialog)
            assert selected is not None
            assert selected.job_id == job.job_id
            await pilot.press("n")

    run(scenario)


def test_should_update_the_main_view_when_a_stream_snapshot_arrives_during_confirmation() -> None:
    # Given: the running job's stop confirmation is open.
    stream = RecordedStream(fixture_lines("watch-running.jsonl"))
    transport = RecordedTransport({("queue", "list"): "queue-list-running.json"}, [stream])
    app = BenchmarkApp(recorded_client(transport))

    async def scenario() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            await wait_until(
                pilot, lambda: app.watch_snapshot is not None and bool(app.rows), "loaded"
            )
            await pilot.press("s")
            assert isinstance(app.screen, ConfirmDialog)
            snapshot = app.watch_snapshot
            assert snapshot is not None

            # When: a complete fresh observation arrives without closing the modal.
            app.apply_watch_snapshot(snapshot)
            await pilot.pause()

            # Then: background rendering did not target the modal's unrelated widget tree.
            assert isinstance(app.screen, ConfirmDialog)
            assert app.stream_state == "live"
            await pilot.press("n")
            assert app.query_one("#queue-table", DataTable).row_count == len(app.rows)

    run(scenario)


def test_should_keep_a_rejected_bundle_visible_when_report_verification_fails() -> None:
    # Given: the real structured refusal produced by a malformed completed bundle.
    transport = RecordedTransport(
        {
            ("queue", "list"): "queue-list-finished.json",
            ("report",): "error-results-unverified.json",
        },
        [RecordedStream(fixture_lines("watch-finished.jsonl"))],
    )
    app = BenchmarkApp(recorded_client(transport))

    async def scenario() -> None:
        async with app.run_test(size=(100, 32)) as pilot:
            await wait_until(pilot, lambda: bool(app.rows), "queue loaded")

            # When: results are refreshed.
            await pilot.press("3", "r")
            await wait_until(
                pilot,
                lambda: (
                    "BENCH_RESULTS_UNVERIFIED"
                    in str(app.query_one("#results-headline", Static).content)
                ),
                "refusal visible",
            )

            # Then: it is not presented as an empty result or a surviving old report.
            assert app.results_summary is None
            assert app.query_one("#results-table", DataTable).row_count == 0
            assert "result-invalid" in str(app.query_one("#results-headline", Static).content)

    run(scenario)
