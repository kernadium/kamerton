"""The harness commands this client uses, built only from the documented command line.

Each call starts one harness process with `--json` (or the `watch --jsonl` stream) and reads
its versioned output. Nothing here opens a harness file or imports harness code: the harness
is reached through a transport, which production code backs with subprocesses and tests back
with recorded output.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .envelope import CommandOutput, read_envelope
from .fields import Fields
from .plan import PlanPreview, read_plan
from .queue import QueueReceipt, QueueSnapshot, read_queue_add, read_queue_control, read_queue_list
from .readiness import ReadinessReport, read_readiness
from .results import MeasurementReport, UnrenderedReport, read_report


def validate_actor(value: str) -> str:
    """The public audit-label grammar; this label is never authentication."""

    if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value, flags=re.ASCII) is None:
        raise ValueError(
            "actor must contain 1-64 ASCII letters, digits, dots, underscores or hyphens"
        )
    return value


class LineStream(Protocol):
    """A running `watch --jsonl --follow` process."""

    def lines(self) -> AsyncGenerator[str]: ...

    async def close(self) -> CommandOutput: ...


class HarnessTransport(Protocol):
    async def run(self, arguments: Sequence[str]) -> CommandOutput: ...

    async def open_stream(self, arguments: Sequence[str]) -> LineStream: ...


@dataclass(frozen=True)
class HarnessLocation:
    """Which repository and state directory the harness commands address."""

    repository_root: Path
    state_root: Path | None

    def arguments(self) -> list[str]:
        values = ["--repository-root", str(self.repository_root)]
        if self.state_root is not None:
            values += ["--state-root", str(self.state_root)]
        return values


def new_request_identity() -> str:
    """A fresh idempotency key; the harness admits [A-Za-z0-9][A-Za-z0-9._:-]{0,127}."""

    return f"tui-{uuid.uuid4().hex}"


class HarnessClient:
    """Typed calls for the queue, readiness, plan preview, results and the watch stream.

    Every queue change carries the revision this client last saw. The harness refuses a stale
    revision (BENCH_QUEUE_REVISION) instead of applying a change to a queue the user did not see.
    The actor is the harness's audit label, not authentication.
    """

    def __init__(
        self,
        transport: HarnessTransport,
        location: HarnessLocation,
        actor: str,
        request_identity: Callable[[], str] = new_request_identity,
    ) -> None:
        validate_actor(actor)
        self._transport = transport
        self._location = location
        self.actor = actor
        self._request_identity = request_identity

    async def _command(self, command: str, words: Sequence[str]) -> Fields:
        arguments = [*words, *self._location.arguments(), "--json"]
        return read_envelope(await self._transport.run(arguments), command)

    def _change(self, expected_revision: int) -> list[str]:
        return [
            "--expected-revision",
            str(expected_revision),
            "--client-request-id",
            self._request_identity(),
            "--actor",
            self.actor,
        ]

    async def queue(self) -> QueueSnapshot:
        return read_queue_list(await self._command("queue.list", ["queue", "list"]))

    async def readiness(self) -> ReadinessReport:
        return read_readiness(await self._command("readiness", ["readiness"]))

    async def preview_plan(self, plan_path: str) -> PlanPreview:
        return read_plan(await self._command("plan", ["plan", "--plan", plan_path]))

    async def append_job(self, plan_path: str, expected_revision: int) -> QueueReceipt:
        words = ["queue", "add", "--plan", plan_path, *self._change(expected_revision)]
        return read_queue_add(await self._command("queue.add", words))

    async def remove_job(self, job_id: str, expected_revision: int) -> QueueReceipt:
        return await self._control("remove", job_id, expected_revision)

    async def pause_dispatch(self, expected_revision: int) -> QueueReceipt:
        return await self._control("pause", None, expected_revision)

    async def resume_dispatch(self, expected_revision: int) -> QueueReceipt:
        return await self._control("resume", None, expected_revision)

    async def stop_job(self, job_id: str, expected_revision: int) -> QueueReceipt:
        """The harness calls this `cancel`: the attempt stops and keeps partial evidence only."""

        return await self._control("cancel", job_id, expected_revision)

    async def _control(
        self, operation: str, job_id: str | None, expected_revision: int
    ) -> QueueReceipt:
        words = ["queue", operation]
        if job_id is not None:
            words += ["--job-id", job_id]
        words += self._change(expected_revision)
        return read_queue_control(await self._command(f"queue.{operation}", words))

    async def results(self, job_id: str) -> MeasurementReport | UnrenderedReport:
        return read_report(await self._command("report", ["report", "--job-id", job_id]))

    async def open_watch(self) -> LineStream:
        arguments = ["watch", "--jsonl", "--follow", *self._location.arguments()]
        return await self._transport.open_stream(arguments)
