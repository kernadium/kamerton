"""Render observed session state without starting commands or timers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from rich.text import Text
from textual.widgets import RichLog, Select, Static

from ..machine_interface.envelope import HarnessCommandError
from ..machine_interface.fields import HarnessProtocolError
from ..presentation.queue_rows import job_rows, running_rows
from ..presentation.readiness_lines import readiness_banner
from .views import QueueView, ReadinessView, RunningView

if TYPE_CHECKING:
    from .app import BenchmarkApp
BANNER_STYLES = {"warning": "bold #1a1b26 on #e0af68", "clear": "#9ece6a", "unknown": "dim"}


def render_all(app: BenchmarkApp) -> None:
    app.rows = job_rows(app.queue_snapshot, app.watch_snapshot) if app.queue_snapshot else ()
    app.query_one(QueueView).show(app.rows)
    choices = tuple((f"{row.plan_id} · {row.job_id}", row.job_id) for row in app.rows)
    if choices != app._result_choices:
        app._result_choices = choices
        selector = app.query_one("#results-job", Select)
        previous = selector.value
        selector.set_options(choices)
        if previous in {job_id for _label, job_id in choices}:
            selector.value = previous
        elif choices:
            selector.value = choices[0][1]
    running = running_rows(app.queue_snapshot, app.watch_snapshot)
    app.query_one(RunningView).show(running, app.stream_state == "live")
    app.query_one(ReadinessView).show(app.readiness, app.readiness_received)
    app.render_status_line()
    banner = readiness_banner(app.readiness)
    app.query_one("#readiness-banner", Static).update(
        Text(f" {banner.text}", style=BANNER_STYLES[banner.level])
    )
    app.refresh_bindings()


def render_status_line(app: BenchmarkApp) -> None:
    text = Text()
    text.append(" Kamerton benchmark ", style="bold #1a1b26 on #7aa2f7")
    snapshot = app.queue_snapshot
    if snapshot is None:
        text.append("  queue not loaded", style="dim")
    else:
        text.append(f"  {snapshot.queue_id}  revision {snapshot.revision}  ")
        if snapshot.dispatch_paused:
            text.append("dispatch paused", style="bold #e0af68")
        else:
            text.append("dispatch active", style="#9ece6a")
    stream_styles = {
        "live": ("● stream live", "#9ece6a"),
        "connecting": ("◌ connecting", "dim"),
    }
    label, style = stream_styles.get(app.stream_state, ("○ stream ended", "bold #f7768e"))
    text.append(f"  {label}", style=style)
    text.append(f"  actor {app.client.actor}", style="dim")
    app.query_one("#status-line", Static).update(text)


def record(app: BenchmarkApp, message: str, severity: str = "information") -> None:
    stamp = datetime.now(UTC).strftime("%H:%M:%S")
    app.activity_entries.append(message)
    style = {"error": "#f7768e", "warning": "#e0af68"}.get(severity, "")
    app.query_one("#activity", RichLog).write(Text(f"{stamp}  {message}", style=style))
    if severity == "error":
        app.notify(message, severity="error", markup=False)
    elif severity == "warning":
        app.notify(message, severity="warning", markup=False)


def describe_failure(error: Exception) -> str:
    if isinstance(error, HarnessCommandError):
        if error.code == "BENCH_QUEUE_REVISION":
            return (
                f"the queue changed since this screen loaded it ({error.message}); "
                "it has been reloaded, so check it and try again"
            )
        return f"refused by the harness: {error.code}: {error.message}"
    if isinstance(error, HarnessProtocolError):
        return f"unreadable harness output: {error}"
    return f"could not run the harness: {error}"
