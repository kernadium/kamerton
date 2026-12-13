"""Queue documents: `queue list`, `queue add` and the four queue controls."""

from __future__ import annotations

from dataclasses import dataclass

from .fields import Fields

CELL_STATES = frozenset({"queued", "running"})
CONTROL_OPERATIONS = frozenset({"remove", "pause", "resume", "cancel"})


@dataclass(frozen=True)
class QueueCell:
    """One planned cell as the queue lists it.

    The harness keeps a finished cell in state "running" with its attempt identity; whether
    that attempt has finished is reported only by the watch stream's attempt_terminal events.
    """

    cell_id: str
    state: str
    attempt_id: str | None


@dataclass(frozen=True)
class QueueJob:
    job_id: str
    plan_id: str
    plan_path: str
    stop_requested: bool
    cells: tuple[QueueCell, ...]


@dataclass(frozen=True)
class QueueSnapshot:
    queue_id: str
    revision: int
    dispatch_paused: bool
    jobs: tuple[QueueJob, ...]


@dataclass(frozen=True)
class QueueReceipt:
    """The harness's answer to one queue change; `changed` is false for a replayed request."""

    operation: str
    job_id: str | None
    changed: bool
    resulting_revision: int
    client_request_id: str


def read_queue_list(data: Fields) -> QueueSnapshot:
    data.constant("kind", "queue_list")
    return QueueSnapshot(
        queue_id=data.text("queue_id"),
        revision=data.integer("revision"),
        dispatch_paused=data.flag("paused"),
        jobs=tuple(_read_job(job) for job in data.children("jobs")),
    )


def _read_job(job: Fields) -> QueueJob:
    return QueueJob(
        job_id=job.text("job_id"),
        plan_id=job.text("plan_id"),
        plan_path=job.text("plan_path"),
        stop_requested=job.flag("cancel_requested"),
        cells=tuple(
            QueueCell(
                cell_id=cell.text("cell_id"),
                state=cell.choice("state", CELL_STATES),
                attempt_id=cell.optional_text("attempt_id"),
            )
            for cell in job.children("cells")
        ),
    )


def read_queue_add(data: Fields) -> QueueReceipt:
    data.constant("kind", "queue_add")
    return QueueReceipt(
        operation="add",
        job_id=data.text("job_id"),
        changed=data.flag("changed"),
        resulting_revision=data.integer("resulting_revision"),
        client_request_id=data.text("client_request_id"),
    )


def read_queue_control(data: Fields) -> QueueReceipt:
    data.constant("kind", "queue_control")
    return QueueReceipt(
        operation=data.choice("operation", CONTROL_OPERATIONS),
        job_id=data.optional_text("job_id"),
        changed=data.flag("changed"),
        resulting_revision=data.integer("resulting_revision"),
        client_request_id=data.text("client_request_id"),
    )
