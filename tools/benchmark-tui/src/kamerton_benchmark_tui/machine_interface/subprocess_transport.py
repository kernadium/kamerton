"""Production transport: one harness process per command, plus the long-lived watch process."""

from __future__ import annotations

import asyncio
import contextlib
import signal
from asyncio.subprocess import DEVNULL, PIPE, Process
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path

from .envelope import CommandOutput

# derived: the largest event, readiness_observed, was about 1.7 KiB in the recorded fixtures
# and its schema allows at most five warnings; a longer line ends the stream with an error
# instead of being truncated. Raising it only admits longer lines.
STREAM_LINE_LIMIT_BYTES = 1 << 20
# derived: the harness watch loop polls once per second (POLL_INTERVAL_SECONDS = 1) and exits
# cleanly on SIGINT; five polls leave room for a busy machine before the process is killed.
STREAM_STOP_GRACE_SECONDS = 5.0


class SubprocessTransport:
    """Runs `<command prefix> <arguments>`; the prefix is e.g. ["kamerton-benchmark"]."""

    def __init__(self, command_prefix: Sequence[str], working_directory: Path) -> None:
        if not command_prefix:
            raise ValueError("the harness command prefix is empty")
        self._prefix = list(command_prefix)
        self._working_directory = working_directory

    async def run(self, arguments: Sequence[str]) -> CommandOutput:
        process = await asyncio.create_subprocess_exec(
            *self._prefix,
            *arguments,
            stdin=DEVNULL,
            stdout=PIPE,
            stderr=PIPE,
            cwd=self._working_directory,
        )
        try:
            standard_output, standard_error = await process.communicate()
            return CommandOutput(await process.wait(), standard_output, standard_error)
        except asyncio.CancelledError:
            await _stop_process(process)
            raise

    async def open_stream(self, arguments: Sequence[str]) -> SubprocessLineStream:
        process = await asyncio.create_subprocess_exec(
            *self._prefix,
            *arguments,
            stdin=DEVNULL,
            stdout=PIPE,
            stderr=PIPE,
            cwd=self._working_directory,
            limit=STREAM_LINE_LIMIT_BYTES,
        )
        return SubprocessLineStream(process)


class SubprocessLineStream:
    def __init__(self, process: Process) -> None:
        if process.stdout is None or process.stderr is None:
            raise ValueError("the watch process needs piped output")
        self._process = process
        self._standard_output = process.stdout
        self._error_output = asyncio.create_task(process.stderr.read())
        self._stopping: asyncio.Task[CommandOutput] | None = None

    async def lines(self) -> AsyncGenerator[str]:
        while line := await self._standard_output.readline():
            yield line.decode("utf-8", errors="replace")

    async def close(self) -> CommandOutput:
        """Stop the watch process once: one SIGINT, then a kill after the grace period.

        Callers may race (the reading worker and app shutdown); they share one stop, because a
        second SIGINT would interrupt the harness's own clean exit.
        """

        if self._stopping is None:
            self._stopping = asyncio.ensure_future(self._stop())
        return await asyncio.shield(self._stopping)

    async def _stop(self) -> CommandOutput:
        exit_status = await _stop_process(self._process)
        return CommandOutput(exit_status, b"", await self._error_output)


async def _stop_process(process: Process) -> int:
    """Join each owned child, even when its reading task is cancelled."""

    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.send_signal(signal.SIGINT)
        try:
            await asyncio.wait_for(process.wait(), STREAM_STOP_GRACE_SECONDS)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
    return await process.wait()
