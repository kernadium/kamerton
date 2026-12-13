"""The `watch --jsonl` stream, folded into whole snapshots.

The harness re-emits its complete current snapshot whenever anything changes. Version 1 has no
explicit frame marker: a snapshot starts with `queue_revised` and ends with
`readiness_observed`, which is the order `watch_events` produces. Sequence numbers increase
across snapshots. Events are disposable projections (`authoritative: false`); the queue list
remains the authority for queue contents.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .fields import Fields, HarnessProtocolError
from .readiness import ReadinessReport, read_readiness

EVENT_SCHEMA = "kamerton.benchmark-event/v1"
EVENT_KINDS = frozenset(
    {"queue_revised", "running_attempt", "attempt_terminal", "cell_completed", "readiness_observed"}
)
DISPOSITIONS = frozenset({"succeeded", "failed", "timed_out", "cancelled", "superseded"})
EXECUTION_STATES = frozenset({"running", "interrupted"})


@dataclass(frozen=True)
class RunningAttempt:
    """An attempt the queue lists as running and whose terminal record does not exist yet.

    `execution_state` is "interrupted" when no runner holds the runner lock.
    """

    job_id: str
    cell_id: str
    attempt_id: str
    stop_requested: bool
    runner_active: bool
    execution_state: str


@dataclass(frozen=True)
class FinishedAttempt:
    attempt_id: str
    job_id: str
    disposition: str


@dataclass(frozen=True)
class CompletedCell:
    job_id: str
    cell_id: str
    bundle: str


@dataclass(frozen=True)
class WatchSnapshot:
    queue_id: str
    revision: int
    running: tuple[RunningAttempt, ...]
    finished: tuple[FinishedAttempt, ...]
    completed: tuple[CompletedCell, ...]
    readiness: ReadinessReport

    def disposition_of(self, attempt_id: str) -> str | None:
        for attempt in self.finished:
            if attempt.attempt_id == attempt_id:
                return attempt.disposition
        return None

    def running_attempt(self, job_id: str, cell_id: str) -> RunningAttempt | None:
        for attempt in self.running:
            if attempt.job_id == job_id and attempt.cell_id == cell_id:
                return attempt
        return None


@dataclass
class _OpenSnapshot:
    queue_id: str
    revision: int
    running: list[RunningAttempt] = field(default_factory=list)
    finished: list[FinishedAttempt] = field(default_factory=list)
    completed: list[CompletedCell] = field(default_factory=list)


class WatchSnapshotAssembler:
    """Feed JSONL lines in order; each complete snapshot is returned once."""

    def __init__(self) -> None:
        self._open: _OpenSnapshot | None = None
        self._last_sequence: int | None = None

    def finish(self) -> None:
        """A stream ending inside a snapshot is incomplete, even with a successful exit."""

        if self._open is not None:
            raise HarnessProtocolError("watch stream ended inside an incomplete snapshot")

    def feed(self, line: str) -> WatchSnapshot | None:
        if not line.strip():
            return None
        try:
            document = json.loads(line)
        except json.JSONDecodeError as error:
            raise HarnessProtocolError(f"watch line is not JSON: {line[:120]!r}") from error
        event = Fields(document, "watch event")
        event.constant("schema", EVENT_SCHEMA)
        event.constant("authoritative", False)
        sequence = event.integer("sequence")
        if self._last_sequence is not None and sequence <= self._last_sequence:
            raise HarnessProtocolError(f"watch sequence {sequence} after {self._last_sequence}")
        self._last_sequence = sequence
        kind = event.choice("kind", EVENT_KINDS)
        if kind == "queue_revised":
            if self._open is not None:
                raise HarnessProtocolError("watch snapshot started before the previous one ended")
            self._open = _OpenSnapshot(event.text("queue_id"), event.integer("revision"))
            return None
        snapshot = self._open
        if snapshot is None:
            raise HarnessProtocolError(f"watch event {kind!r} arrived outside a snapshot")
        if kind == "readiness_observed":
            self._open = None
            return WatchSnapshot(
                queue_id=snapshot.queue_id,
                revision=snapshot.revision,
                running=tuple(snapshot.running),
                finished=tuple(snapshot.finished),
                completed=tuple(snapshot.completed),
                readiness=read_readiness(event.child("readiness")),
            )
        _add_event(snapshot, kind, event)
        return None


def _add_event(snapshot: _OpenSnapshot, kind: str, event: Fields) -> None:
    if kind == "running_attempt":
        snapshot.running.append(
            RunningAttempt(
                job_id=event.text("job_id"),
                cell_id=event.text("cell_id"),
                attempt_id=event.text("attempt_id"),
                stop_requested=event.flag("cancel_requested"),
                runner_active=event.flag("runner_active"),
                execution_state=event.choice("execution_state", EXECUTION_STATES),
            )
        )
    elif kind == "attempt_terminal":
        snapshot.finished.append(
            FinishedAttempt(
                attempt_id=event.text("attempt_id"),
                job_id=event.text("job_id"),
                disposition=event.choice("disposition", DISPOSITIONS),
            )
        )
    else:
        snapshot.completed.append(
            CompletedCell(
                job_id=event.text("job_id"),
                cell_id=event.text("cell_id"),
                bundle=event.text("bundle"),
            )
        )
