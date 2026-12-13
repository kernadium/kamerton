"""Exercise the current executable interface without running an engine or reading its store."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import pytest
from kamerton_benchmark_tui.launcher import harness_command
from kamerton_benchmark_tui.machine_interface.client import HarnessClient, HarnessLocation
from kamerton_benchmark_tui.machine_interface.events import WatchSnapshotAssembler
from kamerton_benchmark_tui.machine_interface.subprocess_transport import SubprocessTransport
from kamerton_benchmark_tui.textual_frontend.app import BenchmarkApp
from recorded_harness import run

pytestmark = pytest.mark.timing

ROOT = Path(__file__).parents[3]
# Derived: the real CLI loads validators at startup; ten seconds bounds this host-only smoke.
STARTUP_SECONDS = 10.0


def live_client() -> HarnessClient:
    """The launcher's own default command line, against a fresh state in this checkout."""
    state = Path("build/benchmark/tui-live") / uuid.uuid4().hex
    transport = SubprocessTransport(harness_command(ROOT), ROOT)
    return HarnessClient(transport, HarnessLocation(ROOT, state), "operator")


def test_should_read_a_complete_current_snapshot_when_the_real_cli_is_watched() -> None:
    # Given: a fresh state addressed only through the current command line.
    client = live_client()

    async def scenario() -> None:
        queue = await client.queue()
        assert queue.jobs == ()
        stream = await client.open_watch()
        assembler = WatchSnapshotAssembler()
        lines = stream.lines()

        # When: the real process emits its complete first snapshot.
        try:
            while True:
                line = await asyncio.wait_for(anext(lines), STARTUP_SECONDS)
                if (snapshot := assembler.feed(line)) is not None:
                    break
            assembler.finish()
        finally:
            await lines.aclose()
            output = await stream.close()

        # Then: both interfaces agree and closing the viewer is a clean CLI exit.
        assert snapshot.queue_id == queue.queue_id
        assert snapshot.revision == queue.revision
        assert snapshot.running == ()
        assert output.exit_status == 0
        assert output.standard_error == b""

    run(scenario)


def test_should_keep_the_real_stream_live_when_the_app_opens_on_an_empty_queue() -> None:
    # Given: the actual app and subprocess client, not a fixture transport.
    app = BenchmarkApp(live_client())

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            # When: the two independent startup commands finish.
            async with asyncio.timeout(STARTUP_SECONDS):
                while app.queue_snapshot is None or app.stream_state != "live":
                    await pilot.pause(0.01)
            stream = app._watch_stream

            # Then: no rows or execution progress are invented for an empty queue.
            assert app.rows == ()
            assert stream is not None
            await pilot.press("q")
        assert stream is not None
        assert (await stream.close()).exit_status == 0

    run(scenario)
