"""Queue view and queue actions, driven with Textual's pilot against recorded harness output."""

from __future__ import annotations

import pytest
from kamerton_benchmark_tui.machine_interface.envelope import read_envelope
from kamerton_benchmark_tui.machine_interface.queue import read_queue_add
from kamerton_benchmark_tui.textual_frontend.app import BenchmarkApp
from kamerton_benchmark_tui.textual_frontend.dialogs import AppendJobDialog, ConfirmDialog
from recorded_harness import (
    REVISION_AFTER_REMOVE,
    RecordedStream,
    RecordedTransport,
    fixture_lines,
    recorded_client,
    recorded_output,
    run,
    wait_until,
)
from textual.pilot import Pilot
from textual.widgets import Button, DataTable, Input, Static

pytestmark = pytest.mark.timing

SIZE = (150, 45)

TRAIN_JOB = read_queue_add(
    read_envelope(recorded_output("queue-add-optimized-train.json"), "queue.add")
).job_id
EDUCATIONAL_JOB = read_queue_add(
    read_envelope(recorded_output("queue-add-educational.json"), "queue.add")
).job_id


def queue_app(
    queue_fixtures: list[str], watch_fixture: str, **responses: str
) -> tuple[BenchmarkApp, RecordedTransport]:
    """The first queue fixture answers until a recorded change; the second answers after it."""

    recorded = {tuple(words.split("_")): name for words, name in responses.items()}
    after = {words: queue_fixtures[-1] for words in recorded if len(queue_fixtures) > 1}
    recorded["queue", "list"] = queue_fixtures[0]
    stream = RecordedStream(fixture_lines(watch_fixture))
    transport = RecordedTransport(recorded, [stream], queue_after=after)
    return BenchmarkApp(recorded_client(transport)), transport


async def loaded(pilot: Pilot[None], app: BenchmarkApp) -> None:
    await wait_until(
        pilot,
        lambda: app.queue_snapshot is not None and app.stream_state == "live",
        "the queue and the stream are loaded",
    )


def test_should_show_each_job_and_the_revision_when_three_jobs_are_queued() -> None:
    # Given:
    app, _transport = queue_app(["queue-list-three-queued.json"], "watch-three-queued.jsonl")

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            # When:
            await loaded(pilot, app)

            # Then:
            table = app.query_one("#queue-table", DataTable)
            plans = [str(table.get_row_at(index)[2]) for index in range(table.row_count)]
            assert plans == [
                "dotnet-educational-forward",
                "dotnet-optimized-ordinary-train",
                "dotnet-optimized-forward",
            ]
            status = str(app.query_one("#status-line", Static).content)
            assert "revision 3" in status
            assert "dispatch active" in status
            assert "stream live" in status

    run(scenario)


def test_should_pause_with_the_seen_revision_when_p_is_pressed() -> None:
    # Given:
    app, transport = queue_app(
        ["queue-list-three-queued.json", "queue-list-paused.json"],
        "watch-three-queued.jsonl",
        queue_pause="queue-pause.json",
    )

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)

            # When:
            await pilot.press("p")
            await wait_until(
                pilot,
                lambda: "dispatch paused" in str(app.query_one("#status-line", Static).content),
                "the paused queue is shown",
            )

            # Then:
            pause = transport.calls_for("queue", "pause")
            assert pause[0][2:4] == ["--expected-revision", "3"]
            assert pause[0][pause[0].index("--actor") + 1] == "operator"
            assert "done at revision 4" in app.activity_entries[-1]
            assert app.check_action("resume_dispatch", ()) is True
            assert app.check_action("pause_dispatch", ()) is False

    run(scenario)


def test_should_remove_the_selected_job_when_removal_is_confirmed() -> None:
    # Given:
    app, transport = queue_app(
        ["queue-list-three-queued.json", "queue-list-after-remove.json"],
        "watch-three-queued.jsonl",
        queue_remove="queue-remove.json",
    )

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)
            await pilot.press("down")

            # When:
            await pilot.press("d")
            assert isinstance(app.screen, ConfirmDialog)
            await pilot.press("y")
            await wait_until(
                pilot,
                lambda: (
                    app.queue_snapshot is not None
                    and app.queue_snapshot.revision == REVISION_AFTER_REMOVE
                ),
                "the queue reloads",
            )

            # Then:
            remove = transport.calls_for("queue", "remove")
            assert remove[0][2:6] == ["--job-id", TRAIN_JOB, "--expected-revision", "3"]

    run(scenario)


def test_should_leave_the_queue_unchanged_when_removal_is_declined() -> None:
    # Given:
    app, transport = queue_app(["queue-list-three-queued.json"], "watch-three-queued.jsonl")

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)

            # When:
            await pilot.press("d")
            await pilot.press("n")
            await pilot.pause()

            # Then:
            assert not isinstance(app.screen, ConfirmDialog)
            assert transport.calls_for("queue", "remove") == []

    run(scenario)


def test_should_offer_no_removal_when_the_selected_job_is_running() -> None:
    # Given:
    app, _transport = queue_app(["queue-list-running.json"], "watch-running.jsonl")

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)

            # When:
            await pilot.press("d")
            await pilot.pause()

            # Then:
            assert app.check_action("remove_job", ()) is None
            assert not isinstance(app.screen, ConfirmDialog)
            assert app.check_action("stop_job", ()) is True

    run(scenario)


def test_should_stop_the_running_job_when_stopping_is_confirmed() -> None:
    # Given:
    app, transport = queue_app(
        ["queue-list-running.json", "queue-list-stop-requested.json"],
        "watch-running.jsonl",
        queue_cancel="queue-cancel.json",
    )

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)

            # When:
            await pilot.press("s")
            await pilot.press("y")
            await wait_until(
                pilot,
                lambda: (
                    bool(transport.calls_for("queue", "cancel"))
                    and "done at revision 8" in "".join(app.activity_entries)
                ),
                "the stop is acknowledged",
            )

            # Then:
            cancel = transport.calls_for("queue", "cancel")
            assert cancel[0][2:6] == ["--job-id", EDUCATIONAL_JOB, "--expected-revision", "7"]

    run(scenario)


def test_should_reload_and_ask_for_a_retry_when_the_queue_changed_meanwhile() -> None:
    # Given:
    app, transport = queue_app(
        ["queue-list-three-queued.json"],
        "watch-three-queued.jsonl",
        queue_pause="error-stale-pause.json",
    )

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)
            reloads = len(transport.calls_for("queue", "list"))

            # When:
            await pilot.press("p")
            await wait_until(
                pilot,
                lambda: len(transport.calls_for("queue", "list")) > reloads,
                "the queue reloads after the refusal",
            )

            # Then:
            assert "queue changed since this screen loaded it" in app.activity_entries[-1]
            assert "expected revision 0, observed 2" in app.activity_entries[-1]

    run(scenario)


def test_should_append_only_the_previewed_plan_when_the_preview_succeeds() -> None:
    # Given:
    plan = "tools/benchmark-tui/tests/plans/dotnet-educational-forward.json"
    app, transport = queue_app(
        ["queue-list-three-queued.json"],
        "watch-three-queued.jsonl",
        plan="plan-educational.json",
        queue_add="queue-add-educational.json",
    )

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)
            await pilot.press("a")
            dialog = app.screen
            assert isinstance(dialog, AppendJobDialog)

            # When:
            dialog.query_one("#plan-path", Input).value = plan
            await pilot.press("enter")
            await wait_until(
                pilot,
                lambda: not dialog.query_one("#append", Button).disabled,
                "the preview enables appending",
            )
            preview = str(dialog.query_one("#plan-preview", Static).content)
            await pilot.click("#append")
            await wait_until(
                pilot, lambda: bool(transport.calls_for("queue", "add")), "the job is appended"
            )

            # Then:
            assert "dotnet-educational-forward" in preview
            assert "dotnet_educational" in preview
            add = transport.calls_for("queue", "add")
            assert add[0][2:6] == ["--plan", plan, "--expected-revision", "3"]

    run(scenario)


def test_should_keep_append_disabled_when_the_plan_preview_is_refused() -> None:
    # Given:
    app, transport = queue_app(
        ["queue-list-three-queued.json"],
        "watch-three-queued.jsonl",
        plan="error-plan-missing.json",
    )

    async def scenario() -> None:
        async with app.run_test(size=SIZE) as pilot:
            await loaded(pilot, app)
            await pilot.press("a")
            dialog = app.screen
            assert isinstance(dialog, AppendJobDialog)

            # When:
            dialog.query_one("#plan-path", Input).value = "benchmarks/plans/missing.json"
            await pilot.press("enter")
            await wait_until(
                pilot,
                lambda: "Not appendable" in str(dialog.query_one("#plan-preview", Static).content),
                "the refusal is shown",
            )

            # Then:
            assert "BENCH_PLAN_PATH" in str(dialog.query_one("#plan-preview", Static).content)
            assert dialog.query_one("#append", Button).disabled
            assert transport.calls_for("queue", "add") == []

    run(scenario)
