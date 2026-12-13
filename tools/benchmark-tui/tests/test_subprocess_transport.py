"""The real subprocess boundary must join its children on clean exit and cancellation."""

from __future__ import annotations

import asyncio
import sys
from asyncio.subprocess import Process
from pathlib import Path

import pytest
from kamerton_benchmark_tui.machine_interface.subprocess_transport import SubprocessTransport

pytestmark = pytest.mark.timing

FAKE_COMMAND_EXIT = 2


def test_should_capture_the_exit_and_both_streams_when_an_ordinary_command_finishes() -> None:
    # Given: an actual process with distinct standard output, standard error and exit status.
    transport = SubprocessTransport(
        [
            sys.executable,
            "-c",
            "import sys; print('answer'); print('detail',file=sys.stderr); sys.exit(2)",
        ],
        Path.cwd(),
    )

    # When: the transport waits for the command.
    output = asyncio.run(transport.run([]))

    # Then: it reports the child's facts without interpreting a failure as success.
    assert output.exit_status == FAKE_COMMAND_EXIT
    assert output.standard_output == b"answer\n"
    assert output.standard_error == b"detail\n"


def test_should_send_one_interrupt_and_join_when_two_callers_close_the_same_stream() -> None:
    # Given: a producer that reports one line, then exits cleanly on its first interrupt.
    program = (
        "import signal,sys,time; "
        "signal.signal(signal.SIGINT,lambda *ignored: sys.exit(0)); "
        "print('ready',flush=True); time.sleep(30)"
    )
    transport = SubprocessTransport([sys.executable, "-c", program], Path.cwd())

    async def scenario() -> None:
        stream = await transport.open_stream([])
        lines = stream.lines()
        assert await anext(lines) == "ready\n"

        # When: app shutdown and the reading worker close the same stream concurrently.
        first, second = await asyncio.gather(stream.close(), stream.close())
        await lines.aclose()

        # Then: both callers receive the clean exit of the one owned producer.
        assert first == second
        assert first.exit_status == 0
        assert first.standard_error == b""

    asyncio.run(scenario())


def test_should_refuse_the_command_when_the_executable_cannot_be_started() -> None:
    # Given: a missing executable, not a harness refusal.
    transport = SubprocessTransport(["/missing/kamerton-benchmark"], Path.cwd())

    # When: an ordinary command is started.
    # Then: the missing executable is refused before any envelope exists.
    with pytest.raises(FileNotFoundError):
        asyncio.run(transport.run(["queue", "list"]))


def test_should_join_the_owned_command_when_its_task_is_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real child with its interrupt handler installed before cancellation.
    program = (
        "import signal,sys,time; "
        "signal.signal(signal.SIGINT,lambda *ignored: sys.exit(0)); "
        "print('ready',flush=True); time.sleep(30)"
    )
    transport = SubprocessTransport([sys.executable, "-c", program], Path.cwd())
    original = asyncio.create_subprocess_exec

    async def scenario() -> None:
        ready: asyncio.Future[Process] = asyncio.get_running_loop().create_future()

        async def start(
            *command: str,
            stdin: int,
            stdout: int,
            stderr: int,
            cwd: Path,
        ) -> Process:
            process = await original(*command, stdin=stdin, stdout=stdout, stderr=stderr, cwd=cwd)
            assert process.stdout is not None
            assert await process.stdout.readline() == b"ready\n"
            ready.set_result(process)
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
        task = asyncio.create_task(transport.run([]))
        process = await ready

        # When: quitting the app cancels the command worker.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Then: the interrupt was delivered and the child was reaped, not orphaned.
        assert process.returncode == 0

    asyncio.run(scenario())
