"""Queue and running rows, labelled only from states the harness reported.

The harness has no job-level status: `queue list` keeps a finished cell as "running" with its
attempt identity, and only the watch stream says how that attempt ended. These rules join the
two by attempt identity and label the result; they decide nothing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..machine_interface.events import WatchSnapshot
from ..machine_interface.queue import QueueCell, QueueJob, QueueSnapshot

FINISHED_STATUSES = ("succeeded", "failed", "timed_out", "cancelled", "superseded")
UNFINISHED_STATUSES = ("running", "interrupted", "started")
STATUS_ORDER = (*UNFINISHED_STATUSES, "queued", *FINISHED_STATUSES)
FAILURE_PRECEDENCE = ("failed", "timed_out", "cancelled", "superseded")


@dataclass(frozen=True)
class CellRow:
    cell_id: str
    status: str
    attempt_id: str | None


@dataclass(frozen=True)
class JobRow:
    job_id: str
    plan_id: str
    plan_path: str
    status: str
    cell_summary: str
    stop_requested: bool
    cells: tuple[CellRow, ...]

    @property
    def removable(self) -> bool:
        """The harness removes only jobs whose cells are all still queued."""

        return all(cell.status == "queued" for cell in self.cells)

    @property
    def stoppable(self) -> bool:
        """The harness stops only a job with an attempt that has not finished."""

        return any(cell.status in UNFINISHED_STATUSES for cell in self.cells)

    @property
    def finished_cells(self) -> int:
        return sum(cell.status in FINISHED_STATUSES for cell in self.cells)


@dataclass(frozen=True)
class RunningRow:
    job_id: str
    plan_id: str
    cell_id: str
    attempt_id: str
    execution_state: str
    runner_active: bool
    stop_requested: bool
    finished_cells: int
    total_cells: int


def cell_status(job: QueueJob, cell: QueueCell, watch: WatchSnapshot | None) -> str:
    """queued, a finished disposition, running or interrupted as watched, else started.

    "started" means the queue lists an attempt that the watch stream has not described yet.
    """

    if cell.state == "queued" or cell.attempt_id is None:
        return "queued"
    if watch is not None:
        disposition = watch.disposition_of(cell.attempt_id)
        if disposition is not None:
            return disposition
        running = watch.running_attempt(job.job_id, cell.cell_id)
        if running is not None and running.attempt_id == cell.attempt_id:
            return running.execution_state
    return "started"


def job_status(cell_statuses: tuple[str, ...]) -> str:
    for status in UNFINISHED_STATUSES:
        if status in cell_statuses:
            return status
    if all(status == "queued" for status in cell_statuses):
        return "queued"
    if "queued" in cell_statuses:
        return "partly run"
    for status in FAILURE_PRECEDENCE:
        if status in cell_statuses:
            return status
    return "succeeded"


def cell_summary(cell_statuses: tuple[str, ...]) -> str:
    counts = Counter(cell_statuses)
    return " · ".join(
        f"{counts[status]} {status.replace('_', ' ')}" for status in STATUS_ORDER if counts[status]
    )


def job_rows(queue: QueueSnapshot, watch: WatchSnapshot | None) -> tuple[JobRow, ...]:
    rows: list[JobRow] = []
    for job in queue.jobs:
        cells = tuple(
            CellRow(cell.cell_id, cell_status(job, cell, watch), cell.attempt_id)
            for cell in job.cells
        )
        statuses = tuple(cell.status for cell in cells)
        rows.append(
            JobRow(
                job_id=job.job_id,
                plan_id=job.plan_id,
                plan_path=job.plan_path,
                status=job_status(statuses),
                cell_summary=cell_summary(statuses),
                stop_requested=job.stop_requested,
                cells=cells,
            )
        )
    return tuple(rows)


def running_rows(
    queue: QueueSnapshot | None, watch: WatchSnapshot | None
) -> tuple[RunningRow, ...]:
    """One row per running or interrupted attempt the watch stream reported."""

    if watch is None:
        return ()
    jobs = {row.job_id: row for row in job_rows(queue, watch)} if queue is not None else {}
    rows: list[RunningRow] = []
    for attempt in watch.running:
        job = jobs.get(attempt.job_id)
        rows.append(
            RunningRow(
                job_id=attempt.job_id,
                plan_id=job.plan_id if job is not None else "(queue not loaded)",
                cell_id=attempt.cell_id,
                attempt_id=attempt.attempt_id,
                execution_state=attempt.execution_state,
                runner_active=attempt.runner_active,
                stop_requested=attempt.stop_requested,
                finished_cells=job.finished_cells if job is not None else 0,
                total_cells=len(job.cells) if job is not None else 0,
            )
        )
    return tuple(rows)
