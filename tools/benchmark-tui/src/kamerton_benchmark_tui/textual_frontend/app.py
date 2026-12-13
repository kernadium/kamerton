"""The Textual front end: one client of the harness's versioned machine interface.

It renders what `--json` commands and the `watch --jsonl` stream give it and changes the queue
only through the harness's queue commands. Measurement neutrality: animations are off, nothing
refreshes on a timer, the queue reloads only when the stream reports a new revision, and
loading results during a run asks first, because `report` re-verifies every bundle.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import ClassVar

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.widgets import DataTable, Footer, RichLog, Select, Static, TabbedContent, TabPane

from ..machine_interface.client import HarnessClient, LineStream
from ..machine_interface.envelope import HarnessCommandError
from ..machine_interface.events import WatchSnapshot
from ..machine_interface.fields import HarnessProtocolError
from ..machine_interface.queue import QueueReceipt, QueueSnapshot
from ..machine_interface.readiness import ReadinessReport
from ..machine_interface.results import UnrenderedReport
from ..presentation.queue_rows import JobRow
from ..presentation.result_rows import ReportSummary, summarize_report
from . import display, queue_actions, stream
from .dialogs import request_results
from .display import describe_failure
from .views import QueueView, ReadinessView, ResultsView, RunningView, SelectableTable

type QueueChange = Callable[[int], Awaitable[QueueReceipt]]
HARNESS_FAILURES = (HarnessCommandError, HarnessProtocolError, OSError)
VIEW_PANES = {
    "queue": "queue-pane",
    "running": "running-pane",
    "results": "results-pane",
    "readiness": "readiness-pane",
}
PANE_TABLES = {
    "queue-pane": "#queue-table",
    "running-pane": "#running-table",
    "results-pane": "#results-table",
    "readiness-pane": "#warnings-table",
}
# derived: about a working session of actions; older lines scroll away, nothing is lost that
# the harness does not keep in its own queue history.
ACTIVITY_LINES = 200


class BenchmarkApp(App[None]):
    TITLE = "Kamerton benchmark"
    CSS_PATH = "benchmark.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("1", "show_view('queue')", "Queue", show=False),
        Binding("2", "show_view('running')", "Running", show=False),
        Binding("3", "show_view('results')", "Results", show=False),
        Binding("4", "show_view('readiness')", "Readiness", show=False),
        Binding("a", "append_job", "Append"),
        Binding("d,delete", "remove_job", "Remove"),
        Binding("s", "stop_job", "Stop"),
        Binding("p", "pause_dispatch", "Pause dispatch"),
        Binding("p", "resume_dispatch", "Resume dispatch"),
        Binding("r", "refresh", "Refresh"),
        Binding("w", "reconnect_watch", "Reconnect stream"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, client: HarnessClient) -> None:
        super().__init__()
        self.client = client
        self.animation_level = "none"
        self.queue_snapshot: QueueSnapshot | None = None
        self.watch_snapshot: WatchSnapshot | None = None
        self.readiness: ReadinessReport | None = None
        self.readiness_received = "never"
        self.results_summary: ReportSummary | None = None
        self.stream_state = "connecting"
        self.activity_entries: list[str] = []
        self.rows: tuple[JobRow, ...] = ()
        self._watch_stream: LineStream | None = None
        self._queue_reload_pending = False
        self._queue_refresh_again = False
        self._results_loading = False
        self._mounted = False
        self._result_choices: tuple[tuple[str, str], ...] = ()

    def compose(self) -> ComposeResult:
        yield Static(id="status-line")
        yield Static(id="readiness-banner")
        with TabbedContent(initial="queue-pane", id="views"):
            with TabPane("1 Queue", id="queue-pane"):
                yield QueueView()
            with TabPane("2 Running", id="running-pane"):
                yield RunningView()
            with TabPane("3 Results", id="results-pane"):
                yield ResultsView()
            with TabPane("4 Readiness", id="readiness-pane"):
                yield ReadinessView()
        yield RichLog(id="activity", max_lines=ACTIVITY_LINES, wrap=True)
        yield Footer()

    def on_mount(self) -> None:
        self.theme = "tokyo-night"
        self.call_after_refresh(self.start)

    def start(self) -> None:
        """Render and start reading once the tabbed views have been composed."""

        self._mounted = True
        self.render_all()
        hint = Text("Queue changes and the harness's answers appear here.", style="dim")
        self.query_one("#activity", RichLog).write(hint)
        self.query_one("#queue-table", SelectableTable).focus()
        self.follow_watch()
        self.refresh_queue()

    async def on_unmount(self) -> None:
        stream, self._watch_stream = self._watch_stream, None
        if stream is not None:
            await stream.close()

    # Rendering -------------------------------------------------------------------------------

    def render_all(self) -> None:
        display.render_all(self)

    def render_status_line(self) -> None:
        display.render_status_line(self)

    def record(self, message: str, severity: str = "information") -> None:
        display.record(self, message, severity)

    # Selection and bindings ------------------------------------------------------------------

    def selected_job(self) -> JobRow | None:
        active = self.query_one(TabbedContent).active
        if active not in {"queue-pane", "running-pane"}:
            return None
        key = self.query_one(PANE_TABLES[active], SelectableTable).selected_key()
        job_id = key.split("/", 1)[0] if key else None
        return next((row for row in self.rows if row.job_id == job_id), None)

    def runner_active(self) -> bool:
        watch = self.watch_snapshot
        return watch is not None and any(attempt.runner_active for attempt in watch.running)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """True shows an action, None shows it disabled, False hides it (pause or resume)."""

        del parameters  # no binding here takes action parameters
        if not self._mounted:
            return action == "quit"
        paused = None if self.queue_snapshot is None else self.queue_snapshot.dispatch_paused
        job = self.selected_job() if action in {"remove_job", "stop_job"} else None
        availability = {
            "pause_dispatch": paused is False,
            "resume_dispatch": paused is True,
            "reconnect_watch": self.stream_state == "ended",
            "remove_job": True if job is not None and job.removable else None,
            "stop_job": True if job is not None and job.stoppable else None,
            "append_job": True if paused is not None else None,
        }
        return availability.get(action, True)

    @on(DataTable.RowHighlighted)
    def selection_moved(self) -> None:
        if self.screen_stack:  # highlights can still arrive while the app shuts down
            self.refresh_bindings()

    @on(TabbedContent.TabActivated)
    def view_changed(self, event: TabbedContent.TabActivated) -> None:
        pane = event.pane.id or ""
        if pane in PANE_TABLES:
            self.query_one(PANE_TABLES[pane], SelectableTable).focus()
        self.refresh_bindings()

    def action_show_view(self, view: str) -> None:
        self.query_one(TabbedContent).active = VIEW_PANES[view]

    # The watch stream ------------------------------------------------------------------------

    @work(group="watch", exclusive=True)
    async def follow_watch(self) -> None:
        await stream.follow_watch(self)

    def apply_watch_snapshot(self, snapshot: WatchSnapshot) -> None:
        self.stream_state = "live"
        self.watch_snapshot = snapshot
        self.readiness = snapshot.readiness
        self.readiness_received = datetime.now(UTC).strftime("%H:%M:%S UTC")
        shown = self.queue_snapshot
        if not self._queue_reload_pending and (
            shown is None or snapshot.revision != shown.revision
        ):
            self.refresh_queue()
        self.render_all()

    def watch_ended(self, reason: str) -> None:
        self.stream_state = "ended"
        self.record(f"Event stream ended ({reason}). Press w to reconnect.", "warning")
        self.render_all()

    def action_reconnect_watch(self) -> None:
        self.follow_watch()

    # Queue -----------------------------------------------------------------------------------

    def refresh_queue(self) -> None:
        """Reload the queue now, or once more after the reload already scheduled."""

        if self._queue_reload_pending:
            self._queue_refresh_again = True
            return
        self._queue_reload_pending = True
        self.reload_queue()

    @work(group="queue")
    async def reload_queue(self) -> None:
        await stream.reload_queue(self)

    @work(group="queue-change")
    async def change_queue(self, label: str, change: QueueChange) -> None:
        snapshot = self.queue_snapshot
        if snapshot is None:
            self.record(f"{label}: the queue is not loaded yet; nothing changed.", "warning")
            return
        try:
            receipt = await change(snapshot.revision)
        except HARNESS_FAILURES as error:
            stale = isinstance(error, HarnessCommandError) and error.code == "BENCH_QUEUE_REVISION"
            self.record(
                f"{label} not applied: {describe_failure(error)}.", "warning" if stale else "error"
            )
            self.refresh_queue()
            return
        replay = "" if receipt.changed else " (already applied by an identical request)"
        self.record(f"{label} done at revision {receipt.resulting_revision}{replay}.")
        self.refresh_queue()

    def action_append_job(self) -> None:
        queue_actions.action_append_job(self)

    def append_previewed_plan(self, plan_path: str | None) -> None:
        queue_actions.append_previewed_plan(self, plan_path)

    def action_remove_job(self) -> None:
        queue_actions.action_remove_job(self)

    def removal_answered(self, job_id: str, confirmed: bool | None) -> None:
        queue_actions.removal_answered(self, job_id, confirmed)

    def action_stop_job(self) -> None:
        queue_actions.action_stop_job(self)

    def stop_answered(self, job_id: str, confirmed: bool | None) -> None:
        queue_actions.stop_answered(self, job_id, confirmed)

    def action_pause_dispatch(self) -> None:
        queue_actions.action_pause_dispatch(self)

    def action_resume_dispatch(self) -> None:
        queue_actions.action_resume_dispatch(self)

    # Results and readiness -------------------------------------------------------------------

    def action_refresh(self) -> None:
        active = self.query_one(TabbedContent).active
        if active == "results-pane":
            self.request_results()
        elif active == "readiness-pane":
            self.refresh_readiness()
        else:
            self.refresh_queue()

    def request_results(self) -> None:
        request_results(self)

    def results_answered(self, confirmed: bool | None) -> None:
        if confirmed:
            self.load_results()

    @work(group="results")
    async def load_results(self) -> None:
        if self._results_loading:
            return
        self._results_loading = True
        self.results_summary = None
        job_id = self.query_one("#results-job", Select).value
        if not isinstance(job_id, str):
            self._results_loading = False
            return
        view = self.query_one(ResultsView)
        view.show_message("Loading results: the harness re-verifies every complete bundle …")
        try:
            report = await self.client.results(job_id)
        except HARNESS_FAILURES as error:
            empty = isinstance(error, HarnessCommandError) and error.code == "BENCH_RESULTS_EMPTY"
            if self.query_one("#results-job", Select).value == job_id:
                view.show_message(
                    "No complete result bundle yet."
                    if empty
                    else f"Results: {describe_failure(error)}"
                )
            return
        finally:
            self._results_loading = False
        if self.query_one("#results-job", Select).value != job_id:
            return
        if isinstance(report, UnrenderedReport):
            view.show_message(f"{report.identity} is not rendered here yet; use `report --json`.")
            return
        self.results_summary = summarize_report(report)
        view.show(self.results_summary)

    @on(Select.Changed, "#results-job")
    def results_job_changed(self) -> None:
        self.results_summary = None
        for view in self.query(ResultsView):
            view.show_message(
                "Press r to load this job's verified results. Other jobs are not combined."
            )

    @work(group="readiness")
    async def refresh_readiness(self) -> None:
        try:
            report = await self.client.readiness()
        except HARNESS_FAILURES as error:
            self.record(f"Readiness check failed: {describe_failure(error)}", "error")
            return
        self.readiness = report
        self.readiness_received = datetime.now(UTC).strftime("%H:%M:%S UTC")
        self.render_all()
