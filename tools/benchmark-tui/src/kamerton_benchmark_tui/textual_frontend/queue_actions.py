"""User-confirmed queue actions; all changes use the session's revision-checked client."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from rich.text import Text

from ..presentation.readiness_lines import readiness_banner
from .dialogs import AppendJobDialog, ConfirmDialog
from .display import BANNER_STYLES

if TYPE_CHECKING:
    from .app import BenchmarkApp


def action_append_job(app: BenchmarkApp) -> None:
    banner = readiness_banner(app.readiness)
    reminder = Text(banner.text, style=BANNER_STYLES[banner.level])
    app.push_screen(AppendJobDialog(app.client, reminder), app.append_previewed_plan)


def append_previewed_plan(app: BenchmarkApp, plan_path: str | None) -> None:
    if plan_path is not None:
        app.change_queue(f"Append {plan_path}", partial(app.client.append_job, plan_path))


def action_remove_job(app: BenchmarkApp) -> None:
    job = app.selected_job()
    if job is None or not job.removable:
        return
    dialog = ConfirmDialog(
        "Remove this job from the queue?",
        f"{job.job_id} ({job.plan_id}) has not started. Removing it cannot be undone; "
        "append the plan again to queue it anew.",
        "Remove",
    )
    app.push_screen(dialog, partial(app.removal_answered, job.job_id))


def removal_answered(app: BenchmarkApp, job_id: str, confirmed: bool | None) -> None:
    if confirmed:
        app.change_queue(f"Remove {job_id}", partial(app.client.remove_job, job_id))


def action_stop_job(app: BenchmarkApp) -> None:
    job = app.selected_job()
    if job is None or not job.stoppable:
        return
    dialog = ConfirmDialog(
        "Stop the running job?",
        f"{job.job_id} ({job.plan_id}) is running. The harness cancels the running "
        "attempt: its partial evidence is kept, and it never becomes a result.",
        "Stop",
    )
    app.push_screen(dialog, partial(app.stop_answered, job.job_id))


def stop_answered(app: BenchmarkApp, job_id: str, confirmed: bool | None) -> None:
    if confirmed:
        app.change_queue(f"Stop {job_id}", partial(app.client.stop_job, job_id))


def action_pause_dispatch(app: BenchmarkApp) -> None:
    app.change_queue(
        "Pause dispatch (a running attempt continues; no further job starts)",
        app.client.pause_dispatch,
    )


def action_resume_dispatch(app: BenchmarkApp) -> None:
    app.change_queue("Resume dispatch", app.client.resume_dispatch)
