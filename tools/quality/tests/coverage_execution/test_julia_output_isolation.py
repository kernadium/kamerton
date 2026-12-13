"""Private Julia writer descriptions, bounded forwarding and real process exit semantics."""

from __future__ import annotations

import fcntl
import json
import os
import sys
from pathlib import Path

import pytest
from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_test_executable
from kamerton_quality.execution_resources import run_forwarded
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets, run_registered_gates

_CHILD = """
import fcntl, os, select, sys
for fd in (1, 2):
    os.set_blocking(fd, False)
try:
    size = 4 * max(fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ) for fd in (1, 2)) + 19
except OSError:
    size = 32787
os.write(1, str(size).encode() + b'\\n')
for fd in (1, 2):
    pending = memoryview(bytes([64 + fd]) * size)
    while pending:
        try:
            pending = pending[os.write(fd, pending):]
        except BlockingIOError:
            select.select([], [fd], [])
raise SystemExit(int(sys.argv[1]))
"""


@pytest.mark.parametrize(
    "exit_code", [pytest.param(0, id="success"), pytest.param(7, id="failure-status")]
)
def test_should_isolate_writer_flags_when_a_child_streams_beyond_pipe_capacity(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], exit_code: int
) -> None:
    # Given: blocking captured parent writers and a child that mutates BOTH inherited OFDs.
    descriptors = (sys.stdout.fileno(), sys.stderr.fileno())
    flags = tuple(fcntl.fcntl(fd, fcntl.F_GETFL) for fd in descriptors)
    assert not any(value & os.O_NONBLOCK for value in flags)
    # When: the real isolated launch forwards both streams, including backpressure and failure.
    actual = run_forwarded(
        (sys.executable, "-c", _CHILD, str(exit_code)), cwd=tmp_path, env=os.environ
    )
    observed = capfd.readouterr()
    # Then: no byte is lost/reordered, status is unchanged and parent writers stay blocking.
    assert actual == exit_code
    count, payload = observed.out.split("\n", 1)
    assert payload and set(payload) == {"A"}
    assert observed.err and set(observed.err) == {"B"}
    assert len(payload) == len(observed.err) == int(count)
    assert tuple(fcntl.fcntl(fd, fcntl.F_GETFL) for fd in descriptors) == flags


def test_should_reap_the_root_when_forwarding_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real child that remains alive after publishing its first output chunk.
    pid_file = tmp_path / "child.pid"

    def refuse_forward(_fd: int, _data: object) -> int:
        raise RuntimeError("fixture forwarding cancellation")

    monkeypatch.setattr("kamerton_quality.execution_resources.os.write", refuse_forward)
    # When: a forwarding exception crosses the same production launch boundary.
    with pytest.raises(RuntimeError, match="forwarding cancellation"):
        run_forwarded(
            (
                sys.executable,
                "-c",
                "import os,signal,sys;from pathlib import Path;"
                "Path(sys.argv[1]).write_text(str(os.getpid()));"
                "os.write(1,b'ready');signal.pause()",
                str(pid_file),
            ),
            cwd=tmp_path,
            env=os.environ,
        )
    # Then: the managed root is killed and joined, not abandoned or assigned a success status.
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_should_keep_parent_writers_when_a_julia_startup_exits(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: the same installed Julia host selected by the ordinary test-tool locator.
    root = Path(__file__).resolve().parents[4]
    host = selected_test_executable(root, "julia")
    descriptors = (sys.stdout.fileno(), sys.stderr.fileno())
    flags = tuple(fcntl.fcntl(fd, fcntl.F_GETFL) for fd in descriptors)
    # When: real runtime startup runs no packages, GPU, compiler, mathematics or test suite.
    actual = run_forwarded(
        (host, "--startup-file=no", "--history-file=no", "-e", "exit(0)"),
        cwd=tmp_path,
        env=os.environ,
    )
    # Then: the parent/sibling writers are unchanged rather than repaired after contamination.
    assert actual == 0
    assert tuple(fcntl.fcntl(fd, fcntl.F_GETFL) for fd in descriptors) == flags
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize(
    "exit_code", [pytest.param(0, id="success"), pytest.param(7, id="failure-status")]
)
def test_should_isolate_both_stage_writers_when_a_registered_gate_changes_child_flags(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], exit_code: int
) -> None:
    # Given: a real literal gate that mutates both writers and streams beyond pipe capacity.
    descriptors = (sys.stdout.fileno(), sys.stderr.fileno())
    flags = tuple(fcntl.fcntl(fd, fcntl.F_GETFL) for fd in descriptors)
    assert not any(value & os.O_NONBLOCK for value in flags)
    component = QualityComponent(
        "quality_tools",
        "interpreted",
        Path(),
        {"format": ((sys.executable, "-c", _CHILD, str(exit_code)),)},
        SourceBudgets(450, 80, 300, 10),
    )
    # When: normal gate dispatch, not a substituted launcher, runs that child.
    try:
        passed = run_registered_gates(tmp_path, (component,))
        observed = capfd.readouterr()
        after = tuple(fcntl.fcntl(fd, fcntl.F_GETFL) for fd in descriptors)
    finally:
        # Preserve test isolation even when this control fires against the old launcher.
        for fd, original in zip(descriptors, flags, strict=True):
            fcntl.fcntl(fd, fcntl.F_SETFL, original)
    # Then: status and every stream byte survive; parent/sibling writers never change flags.
    assert passed == (exit_code == 0)
    count, payload = observed.out.split("\n", 1)
    size = int(count)
    assert payload[:size] == "A" * size and observed.err == "B" * size
    assert json.loads(payload[size:])["observed_exit"] == exit_code
    assert after == flags
