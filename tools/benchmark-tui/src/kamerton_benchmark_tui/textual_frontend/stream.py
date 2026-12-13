"""Consume the disposable event stream and make its termination visible."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

from ..machine_interface.envelope import CommandOutput, HarnessCommandError
from ..machine_interface.events import WatchSnapshotAssembler
from ..machine_interface.fields import HarnessProtocolError
from .display import describe_failure

if TYPE_CHECKING:
    from .app import BenchmarkApp


def describe_stream_end(output: CommandOutput) -> str:
    lines = output.standard_error.decode(errors="replace").strip().splitlines()
    detail = " / ".join(lines[-3:]) if lines else "no error output"
    return f"exit {output.exit_status}: {detail}"


async def follow_watch(app: BenchmarkApp) -> None:
    app.stream_state = "connecting"
    app.render_status_line()
    try:
        stream = await app.client.open_watch()
    except OSError as error:
        app.watch_ended(f"could not start: {error}")
        return
    app._watch_stream = stream
    assembler = WatchSnapshotAssembler()
    problem: str | None = None
    try:
        async with contextlib.aclosing(stream.lines()) as lines:
            async for line in lines:
                snapshot = assembler.feed(line)
                if snapshot is not None:
                    app.apply_watch_snapshot(snapshot)
        assembler.finish()
    except (HarnessProtocolError, OSError, ValueError) as error:
        problem = f"unreadable stream: {error}"
    finally:
        app._watch_stream = None
        output = await stream.close()
    app.watch_ended(problem or describe_stream_end(output))


# Derived: at most one catch-up reload follows an in-flight revision change.
QUEUE_RELOADS_PER_REQUEST = 2
HARNESS_FAILURES = (HarnessCommandError, HarnessProtocolError, OSError)


async def reload_queue(app: BenchmarkApp) -> None:
    """One `queue list`, and one more if a change was requested or the stream got ahead.

    Each reload starts a harness process, so the stream's revision decides: a snapshot
    with the revision already shown causes no reload.
    """

    try:
        for _reload in range(QUEUE_RELOADS_PER_REQUEST):
            app._queue_refresh_again = False
            try:
                loaded = await app.client.queue()
            except HARNESS_FAILURES as error:
                app.record(f"Queue reload failed: {describe_failure(error)}", "error")
                return
            app.queue_snapshot = loaded
            app.render_all()
            watched = app.watch_snapshot
            stream_ahead = watched is not None and watched.revision > loaded.revision
            if not (app._queue_refresh_again or stream_ahead):
                return
    finally:
        app._queue_reload_pending = False
