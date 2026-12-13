"""Direct tests for worker logic that normally runs in a child interpreter."""

from __future__ import annotations

import gc
import io
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmark_worker_support import (
    _execute_script,
    _write_executable,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
    require_string,
    sha256_bytes,
)
from kamerton_benchmark.streams import verify_stream_record
from kamerton_benchmark.supervision import worker
from kamerton_benchmark.supervision.process_supervision import UtilizationSampler

_REPETITION_COUNT = 3
_CLOCK_BOUNDARY_COUNT = 2
_CLOCK_TICK_NS = 100


def test_should_capture_session_launch_clock_when_popen_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: prepared launch arguments and a fake Popen that records its admission order.
    events: list[str] = []

    def clock() -> int:
        events.append("launch_clock")
        return _CLOCK_TICK_NS

    def spawn(*_arguments: object, **_options: object) -> SimpleNamespace:
        events.append("Popen")
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(time, "perf_counter_ns", clock)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    # When: the ordinary-session path starts its already-prepared guarded process.
    _process, status, launch_started = worker._start_engine_process(
        -1,
        -1,
        worker.EngineInvocation("forward", "TEST_ONLY", 1000),
        worker.LaunchObservation(UtilizationSampler(enabled=False), None),
        session={},
    )
    assert status is not None
    status.close()
    # Then: one harness clock read is adjacent to actual spawn, not OPEN or preparation.
    assert events == ["launch_clock", "Popen"]
    assert launch_started == _CLOCK_TICK_NS


@pytest.mark.parametrize(
    "stream_states", [pytest.param(False, id="retained"), pytest.param(True, id="streamed")]
)
@pytest.mark.parametrize(
    "operation", [pytest.param("init", id="init"), pytest.param("forward", id="bound-forward")]
)
def test_should_verify_completion_after_stop_when_final_output_bytes_are_consumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream_states: bool, operation: str
) -> None:
    # Given: a no-work process and declared bytes, with an observed deterministic clock.
    work = tmp_path / "work"
    (work / "outputs").mkdir(parents=True)
    declaration: JsonObject = {
        "path": "outputs/state",
        "media_type": "application/vnd.kamerton.tensorpack.v1",
    }
    (work / "request.json").write_bytes(canonical_json_bytes({"expected_outputs": [declaration]}))
    (work / "outputs/state").write_bytes(b"TEST_ONLY_FAKE_FINAL_BYTES")
    (work / "outputs/report.json").write_bytes(b"{}")
    clock_events: list[str] = []

    def clock() -> int:
        clock_events.append("clock")
        return len(clock_events) * _CLOCK_TICK_NS

    def verify(*_arguments: object, **_keywords: object) -> JsonObject:
        assert len(clock_events) == _CLOCK_BOUNDARY_COUNT, (
            "schema/hash/joins ran before the stop clock"
        )
        clock_events.append("verified")
        return {}

    class FakeProcess:
        returncode = 0
        pid = 12345

        def __enter__(self) -> FakeProcess:
            return self

        def __exit__(self, *_arguments: object) -> None:
            pass

    monkeypatch.setattr(time, "perf_counter_ns", clock)
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess())
    monkeypatch.setattr(
        worker, "drain_bounded", lambda *_args, **_kwargs: (b"", b"", "completed", set())
    )
    monkeypatch.setattr(
        worker,
        "terminate_descendants",
        lambda *_args, **_kwargs: "linux_subreaper_procfs_no_survivor_observed",
    )
    monkeypatch.setattr(worker, "consume_completion", verify)
    bundle_fd = os.open(tmp_path, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # When: init or bound ordinary inference is timed, unlike the runtime identity probe.
        result = worker._execute(
            -1,
            bundle_fd,
            {
                "kind": "execute",
                "timeout_milliseconds": 1000,
                "work_directory": "work",
                "operation": operation,
                "measure": True,
                "engine_id": "dotnet_educational",
                "observe_utilization": False,
                "stream_states": stream_states,
                **(
                    {"launch_prefix": [str(tmp_path / "launcher")]}
                    if operation == "forward"
                    else {}
                ),
            },
        )
    finally:
        os.close(bundle_fd)

    # Then: expensive completion authentication happens strictly after the stop boundary.
    assert clock_events == ["clock", "clock", "verified"]
    assert result["duration_ns"] == _CLOCK_TICK_NS
    wall = require_object(result["wall_observation"], "same-boundary wall observation")
    assert wall["duration_ns"] == result["duration_ns"]


def test_should_classify_process_outcomes_when_worker_executes_bound_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: successful, over-producing, and non-terminating executable inodes.
    monkeypatch.setenv("PYTHONPATH", os.fspath(Path(worker.__file__).resolve().parents[1]))
    scripts = {
        "success": "import os\nos.write(1, b'out')\nos.write(2, b'err')\n",
        "overflow": (
            "import os\nchunk = b'x' * 65536\nfor _ in range(32):\n    os.write(1, chunk)\n"
        ),
        "timeout": "import time\ntime.sleep(30)\n",
    }

    # When: every outcome repeats and finalizers run under explicit warning observation.
    successes: list[JsonObject] = []
    timeouts: list[JsonObject] = []
    overflow_codes: list[str] = []
    with warnings.catch_warnings(record=True) as observed_warnings:
        warnings.simplefilter("always", ResourceWarning)
        for repetition in range(_REPETITION_COUNT):
            successes.append(
                _execute_script(
                    tmp_path,
                    f"success-{repetition}",
                    scripts["success"],
                    timeout_ms=10_000,
                )
            )
            with pytest.raises(BenchmarkError) as overflow_error:
                _execute_script(
                    tmp_path,
                    f"overflow-{repetition}",
                    scripts["overflow"],
                    timeout_ms=10_000,
                )
            overflow_codes.append(overflow_error.value.code)
            timeouts.append(
                _execute_script(
                    tmp_path,
                    f"timeout-{repetition}",
                    scripts["timeout"],
                    timeout_ms=10,
                )
            )
        gc.collect()

    # Then: output, overflow, and timeout remain distinct authenticated outcomes.
    assert [result["status"] for result in successes] == ["succeeded"] * _REPETITION_COUNT
    assert [result["exit_code"] for result in successes] == [0] * _REPETITION_COUNT
    assert [
        verify_stream_record(tmp_path / f"bundle-success-{index}" / "work", result["stdout"], "out")
        for index, result in enumerate(successes)
    ] == [b"out"] * _REPETITION_COUNT
    assert [
        verify_stream_record(tmp_path / f"bundle-success-{index}" / "work", result["stderr"], "err")
        for index, result in enumerate(successes)
    ] == [b"err"] * _REPETITION_COUNT
    assert all(
        "base64" not in require_object(result["stdout"], "stdout")
        and "base64" not in require_object(result["stderr"], "stderr")
        for result in successes
    )
    assert overflow_codes == ["BENCH_ENGINE_OUTPUT"] * _REPETITION_COUNT
    assert [result["status"] for result in timeouts] == ["timed_out"] * _REPETITION_COUNT
    cleanups = [
        require_string(result["descendant_cleanup_status"], "descendant cleanup")
        for result in timeouts
    ]
    assert all(cleanup.endswith("no_survivor_observed") for cleanup in cleanups)
    assert not [warning for warning in observed_warnings if warning.category is ResourceWarning]


def test_should_serve_ping_execute_error_and_stop_when_protocol_stream_is_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one authenticated descriptor and all four protocol dispositions in one stream.
    executable = _write_executable(tmp_path / "engine", "pass\n")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    executable_fd = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    bundle_fd = os.open(bundle, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    requests: tuple[JsonObject, ...] = (
        {"kind": "ping"},
        {"kind": "execute"},
        {"kind": "unknown"},
        {"kind": "stop"},
    )
    serialized = b"".join(canonical_json_bytes(request) + b"\n" for request in requests)
    responses: list[JsonObject] = []
    monkeypatch.setattr(worker, "_set_prctl", lambda _option, _value: None)
    monkeypatch.setattr(os, "getppid", lambda: 2)
    monkeypatch.setattr(worker, "verify_executable_descriptor", lambda _fd, _sha: True)
    monkeypatch.setattr(
        worker,
        "_execute",
        lambda _executable, _bundle, _request, _executable_digest: {"kind": "ran"},
    )
    monkeypatch.setattr(worker, "_write_response", responses.append)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(serialized)))
    try:
        # When: the server consumes the bounded newline-framed request stream.
        exit_code = worker.serve(executable_fd, "0" * 64, bundle_fd)
    finally:
        os.close(executable_fd)
        os.close(bundle_fd)

    # Then: success, dispatch, refusal, and orderly shutdown each produce one response.
    assert exit_code == 0
    assert [response["kind"] for response in responses] == ["pong", "ran", "error", "stopped"]
    assert responses[2]["code"] == "BENCH_WORKER_PROTOCOL"


def test_should_forward_off_control_when_authenticated_fake_worker_is_used(tmp_path: Path) -> None:
    # Given: a fake executable inode and explicit off control, with no hardware counters read.
    executable = _write_executable(tmp_path / "engine", "pass\n")
    (tmp_path / "samples/fake").mkdir(parents=True)
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        # When: the private worker protocol executes the same invocation with observation off.
        with worker.WorkerClient(
            descriptor, sha256_bytes(executable.read_bytes()), tmp_path
        ) as client:
            client.disable_utilization_for_qualification()
            response = client.execute("samples/fake", 5)
    finally:
        os.close(descriptor)
    # Then: the engine result is independent and the mandatory diagnostic truthfully declares off.
    utilization = require_object(response["utilization"], "utilization")
    assert response["status"] == "succeeded" and response["exit_code"] == 0
    assert utilization["observer_mode"] == "disabled_qualification_control"
    assert utilization["cpu_status"] == utilization["gpu_status"] == "unassessable"
