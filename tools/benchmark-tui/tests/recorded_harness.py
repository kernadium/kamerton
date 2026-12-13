"""Replay recorded harness output through the TUI's transport interface.

The fixtures are the exact standard output of real harness commands (see manifest.json and
scripts/record_fixtures.py). Commands are matched by their leading words, e.g. ("queue", "list");
every call is kept so a test can check the exact command line the TUI built.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping, Sequence
from pathlib import Path

from kamerton_benchmark_tui.machine_interface.client import HarnessClient, HarnessLocation
from kamerton_benchmark_tui.machine_interface.envelope import CommandOutput
from textual.pilot import Pilot

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
EXIT_STATUS = {str(entry["file"]): int(entry["exit_status"]) for entry in MANIFEST["fixtures"]}
LOCATION = HarnessLocation(Path("/repository"), Path("build/benchmark/tui"))
# Facts of the recorded lifecycle (manifest.json): each queue change advanced the revision.
REVISION_THREE_QUEUED = 3
REVISION_PAUSED = 4
REVISION_AFTER_REMOVE = 11
# Facts of the recording host's readiness, read from readiness-host.json.
RECORDED_LOGICAL_CPUS = 32
# derived: a recorded transport answers at once, so ten milliseconds per wait step only lets
# Textual's message pump run; two hundred steps bound a stuck test at two seconds.
WAIT_STEP_SECONDS = 0.01
WAIT_STEPS = 200


def recorded_output(name: str) -> CommandOutput:
    return CommandOutput(EXIT_STATUS[name], (FIXTURES / name).read_bytes(), b"")


def fixture_lines(name: str) -> list[str]:
    return (FIXTURES / name).read_text().splitlines(keepends=True)


def snapshot_lines(name: str) -> list[list[str]]:
    """The recorded stream split where each snapshot begins (at queue_revised)."""

    snapshots: list[list[str]] = []
    for line in fixture_lines(name):
        if json.loads(line)["kind"] == "queue_revised":
            snapshots.append([])
        snapshots[-1].append(line)
    return snapshots


def command_words(arguments: Sequence[str]) -> tuple[str, ...]:
    words: list[str] = []
    for argument in arguments:
        if argument.startswith("--"):
            break
        words.append(argument)
    return tuple(words)


class RecordedStream:
    """A `watch --jsonl --follow` stand-in; lines can be pushed while the app runs."""

    def __init__(self, lines: Sequence[str] = (), *, stays_open: bool = True) -> None:
        self._pending: asyncio.Queue[str | None] = asyncio.Queue()
        self.push(lines)
        if not stays_open:
            self.end()
        self.exit_status = 0
        self.standard_error = b""
        self.closed = False

    def push(self, lines: Sequence[str]) -> None:
        for line in lines:
            self._pending.put_nowait(line)

    def end(self, exit_status: int = 0, standard_error: bytes = b"") -> None:
        self.exit_status = exit_status
        self.standard_error = standard_error
        self._pending.put_nowait(None)

    async def lines(self) -> AsyncGenerator[str]:
        while (line := await self._pending.get()) is not None:
            yield line

    async def close(self) -> CommandOutput:
        self.closed = True
        return CommandOutput(self.exit_status, b"", self.standard_error)


class RecordedTransport:
    """Answer each command with its recorded output, like a harness whose state can change.

    `queue_after` models that state: after the named command runs, `queue list` answers with
    the given recorded fixture, as the real harness would after that change.
    """

    def __init__(
        self,
        responses: Mapping[tuple[str, ...], str],
        streams: Sequence[RecordedStream] = (),
        queue_after: Mapping[tuple[str, ...], str] | None = None,
    ) -> None:
        self._responses = dict(responses)
        self._queue_after = dict(queue_after or {})
        self._streams = list(streams) or [RecordedStream()]
        self.calls: list[list[str]] = []

    async def run(self, arguments: Sequence[str]) -> CommandOutput:
        self.calls.append(list(arguments))
        words = command_words(arguments)
        if words not in self._responses:
            raise AssertionError(f"no recorded output for {words}")
        output = recorded_output(self._responses[words])
        if words in self._queue_after:
            self._responses["queue", "list"] = self._queue_after[words]
        return output

    async def open_stream(self, arguments: Sequence[str]) -> RecordedStream:
        self.calls.append(list(arguments))
        return self._streams.pop(0) if len(self._streams) > 1 else self._streams[0]

    def calls_for(self, *words: str) -> list[list[str]]:
        return [call for call in self.calls if command_words(call) == words]


def fixed_request_identity() -> str:
    return "tui-test-request"


def recorded_client(transport: RecordedTransport, actor: str = "operator") -> HarnessClient:
    return HarnessClient(transport, LOCATION, actor, fixed_request_identity)


async def wait_until(pilot: Pilot[None], condition: Callable[[], bool], description: str) -> None:
    for _step in range(WAIT_STEPS):
        if condition():
            return
        await pilot.pause(WAIT_STEP_SECONDS)
    raise AssertionError(f"timed out waiting until {description}")


def run(scenario: Callable[[], Coroutine[object, object, None]]) -> None:
    asyncio.run(scenario())
