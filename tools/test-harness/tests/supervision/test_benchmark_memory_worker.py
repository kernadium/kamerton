"""Structural worker clock-boundary controls, never engine timing measurements."""

from __future__ import annotations

import errno
import io
import os
import resource
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_worker_support import _write_executable
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_integer,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_memory import (
    memory_path,
    memory_record,
    validate_memory,
)
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.models import WORKER_RESPONSE_SCHEMA
from kamerton_benchmark.supervision import worker
from kamerton_benchmark.supervision.process_supervision import (
    CLEAN_DESCENDANTS_STATUS,
    UtilizationSampler,
)

_CLOCK_BOUNDARIES = 2


def _supervised_memory(
    directory: Path,
    executable: Path,
    invocation: worker.EngineInvocation,
    observation: worker.LaunchObservation,
) -> tuple[bytes, bytes, str, str, int | None]:
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC)
    work = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return worker._run_engine(descriptor, work, work, invocation, observation)
    finally:
        os.close(work)
        os.close(descriptor)


def test_should_publish_memory_after_stop_when_recorded_ordinary_work_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: declared synthetic completion bytes and a no-work supervised transaction.
    directory = tmp_path / "sample"
    (directory / "outputs").mkdir(parents=True)
    (directory / "request.json").write_bytes(
        canonical_json_bytes(
            {
                "expected_outputs": [
                    {"path": "outputs/value", "media_type": "application/json"},
                ]
            }
        )
    )
    (directory / "outputs/value").write_bytes(b"{}")
    (directory / "outputs/report.json").write_bytes(b"{}")
    events: list[str] = []
    finish = MemorySampler.finish

    def clock() -> int:
        events.append("clock")
        return len(events)

    def memory(sampler: MemorySampler) -> JsonObject:
        assert events == ["clock", "clock"], "memory serialization preceded STOP"
        events.append("memory")
        return finish(sampler)

    def consume(*_args: object, **_kwargs: object) -> JsonObject:
        assert events.count("clock") == _CLOCK_BOUNDARIES
        assert not (directory / "memory.json").exists()
        events.append("verify")
        return {}

    monkeypatch.setattr(time, "perf_counter_ns", clock)
    monkeypatch.setattr(MemorySampler, "finish", memory)
    monkeypatch.setattr(worker, "consume_completion", consume)
    monkeypatch.setattr(
        worker, "_run_engine", lambda *_args: (b"", b"", "completed", CLEAN_DESCENDANTS_STATUS, 0)
    )
    bundle_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # When: the real worker performs its timed streaming transaction and publication.
        result = worker._execute(
            -1,
            bundle_fd,
            {
                "kind": "execute",
                "timeout_milliseconds": 1000,
                "work_directory": "sample",
                "operation": "train",
                "measure": True,
                "engine_id": "dotnet_educational",
                "observe_utilization": False,
                "stream_states": True,
            },
        )
    finally:
        os.close(bundle_fd)

    # Then: neutral memory serialization and completion verification both follow STOP.
    assert events == ["clock", "clock", "memory", "verify"]
    assert result["duration_ns"] == 1
    assert isinstance(result["memory_observation"], dict)


def test_should_retain_external_memory_when_final_byte_drain_fails_and_engine_precreates_a_decoy(
    tmp_path: Path,
) -> None:
    # Given: a real synthetic child which forges a cwd sidecar but omits required final bytes.
    executable = _write_executable(
        tmp_path / "engine",
        "from pathlib import Path\nPath('memory.json').write_text('{\"fake\":true}')\n",
    )
    sample = tmp_path / "samples" / "failed-completion"
    (sample / "outputs").mkdir(parents=True)
    (sample / "request.json").write_bytes(
        canonical_json_bytes(
            {
                "expected_outputs": [{"path": "outputs/missing", "media_type": "application/json"}],
            }
        )
    )
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        with closing(
            worker.WorkerClient(descriptor, sha256_bytes(executable.read_bytes()), tmp_path)
        ) as client:
            client.enable_measurement_state_records()

            # When: actual completion capture refuses the child after its supervised invocation.
            with pytest.raises(BenchmarkError) as caught:
                client.execute("samples/failed-completion", 5, "train", measure=False)
    finally:
        os.close(descriptor)

    # Then: original failure, trusted observation, and engine's untrusted decoy stay distinct.
    assert caught.value.code == "BENCH_FILE_READ"
    assert load_json(sample / "memory.json", "decoy") == {"fake": True}
    assert memory_path(tmp_path, sample).is_file()
    record = memory_record(tmp_path, sample)
    assert record is not None and record["observation"] != {"fake": True}


def test_should_capture_actual_kernel_high_water_when_a_short_child_allocates_after_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real child allocating above this parent's inherited floor, without live procfs.
    allocation = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 + 64 * 1024 * 1024
    sampler = MemorySampler(
        proc_root=tmp_path / "no-proc", sys_root=tmp_path / "no-sys", observe_graphics=False
    )
    original_wait = subprocess.Popen.wait

    def joined_wait(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        assert process.returncode is not None, "Popen.wait reaped ahead of the supervisor"
        return original_wait(process, timeout=timeout)

    def forbidden_poll(_process: subprocess.Popen[bytes]) -> int | None:
        raise AssertionError("Popen.poll reaped ahead of the wait4 owner")

    monkeypatch.setattr(subprocess.Popen, "wait", joined_wait)
    monkeypatch.setattr(subprocess.Popen, "poll", forbidden_poll)
    # When: the actual guard exec, bounded drain and sole supervisor reaper run.
    result = _supervised_memory(
        tmp_path,
        Path(sys.executable),
        worker.EngineInvocation("registered_build", "TEST_ONLY-memory", 3000),
        worker.LaunchObservation(
            UtilizationSampler(enabled=False),
            (sys.executable, "-c", f"payload=bytearray({allocation}); print(len(payload))"),
            memory=sampler,
        ),
    )

    # Then: wait4 retains the real peak, not a guard-only launch RSS or a post-reap failed poll.
    observation = sampler.finish()
    validate_memory(observation)
    high_water = require_object(observation["process_high_water"], "high water")
    assert result[2] == "completed" and result[4] == 0
    assert high_water["status"] == "observed"
    assert require_integer(high_water["value_bytes"], 0, (1 << 53) - 1, "peak") >= allocation
    assert high_water["failure_count"] == 0
    assert "post_exec_kernel_process_high_water_not_concurrent_tree_peak" in str(
        high_water["scope"]
    )


def test_should_not_publish_parent_high_water_when_a_zero_allocation_child_is_reaped(
    tmp_path: Path,
) -> None:
    # Given: an inflated parent and a zero-allocation child; no live procfs fallback is available.
    inflated = bytearray(256 * 1024 * 1024)
    floor = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    sampler = MemorySampler(
        proc_root=tmp_path / "no-proc", sys_root=tmp_path / "no-sys", observe_graphics=False
    )
    # When: the actual guard transmits its inherited floor and execs the short real child.
    result = _supervised_memory(
        tmp_path,
        Path("/usr/bin/true"),
        worker.EngineInvocation("registered_build", "TEST_ONLY-no-allocation", 3000),
        worker.LaunchObservation(
            UtilizationSampler(enabled=False), ("/usr/bin/true",), memory=sampler
        ),
    )
    # Then: the floor is only a refusal basis, never subtracted or labelled engine memory.
    reading = require_object(sampler.finish()["process_high_water"], "high water")
    assert result[4] == 0 and len(inflated) <= floor
    assert reading["status"] == "unknown" and reading["value_bytes"] is None
    assert reading["reason"] == "wait4_high_water_not_above_preexec_floor"


def test_should_return_typed_launch_failure_when_exec_observation_pipe_cannot_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an explicit descriptor exhaustion at the private memory-status pipe allocation.
    def exhausted(_flags: int) -> tuple[int, int]:
        raise OSError(errno.EMFILE, "TEST_ONLY descriptor limit")

    sampler = MemorySampler(sys_root=tmp_path / "no-sys", observe_graphics=False)
    monkeypatch.setattr(os, "pipe2", exhausted)
    # When: the ordinary launch setup allocates the optional status pipe, before Popen.
    with pytest.raises(BenchmarkError, match="exec observation pipe could not start") as error:
        worker._start_engine_process(
            -1,
            -1,
            worker.EngineInvocation("registered_build", "TEST_ONLY", 100),
            worker.LaunchObservation(
                UtilizationSampler(enabled=False), ("/usr/bin/true",), memory=sampler
            ),
        )
    # Then: resource setup refusal stays typed and supplies no engine-start observation.
    assert error.value.code == "BENCH_ENGINE_LAUNCH"
    assert require_object(sampler.finish()["process_high_water"], "HWM")["status"] == "unknown"


@pytest.mark.parametrize(
    "fault,expected_outcome",
    [
        pytest.param("guard", "completed", id="guard-dies-before-ready"),
        pytest.param("exec", "completed", id="failed-engine-exec"),
        pytest.param("timeout", "timed_out", id="deadline-retains-wait4"),
        pytest.param("cancel", "cancelled", id="cancellation-retains-wait4"),
    ],
)
def test_should_keep_reap_ownership_when_guard_launch_or_supervision_does_not_complete_normally(
    tmp_path: Path,
    fault: str,
    expected_outcome: str,
) -> None:
    # Given: an actual bounded child with a planted guard, exec, deadline or cancellation failure.
    executable = _write_executable(tmp_path / "engine", "import time; time.sleep(30)\n")
    if fault == "exec":
        executable.write_bytes(b"TEST_ONLY invalid executable format")
    if fault == "cancel":
        (tmp_path / "cancel.json").write_bytes(b"{}")
    sampler = MemorySampler(sys_root=tmp_path / "no-sys", observe_graphics=False)
    # When: the production guard and supervisor handle the abnormal invocation.
    result = _supervised_memory(
        tmp_path,
        executable,
        worker.EngineInvocation(
            "TEST_ONLY-invalid" if fault == "guard" else "registered_build", "control", 500
        ),
        worker.LaunchObservation(
            UtilizationSampler(enabled=False), (str(executable),), memory=sampler
        ),
    )

    # Then: the wait4 owner joins the child, and guard-only RSS never becomes engine evidence.
    document = sampler.finish()
    validate_memory(document)
    assert result[2] == expected_outcome and isinstance(result[4], int) and result[4] != 0
    if fault in {"guard", "exec", "cancel"}:
        assert require_object(document["process_high_water"], "high water")["status"] == "unknown"
    if fault in {"timeout", "cancel"}:
        high_water = require_object(document["process_high_water"], "high water")
        assert require_integer(high_water["attempt_count"], 0, (1 << 53) - 1, "attempts") >= 1
        assert require_integer(high_water["failure_count"], 0, (1 << 53) - 1, "failures") >= 1
        assert high_water["reason"] in {
            "guard_exec_floor_unavailable",
            "wait4_high_water_not_above_preexec_floor",
        }
    main = require_object(document["main_memory"], "RSS")
    if fault != "timeout":
        assert main["status"] == "unknown" and main["attempt_count"] == 0
    assert main["failure_count"] == 0


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(("ping", "train", True, True, WORKER_RESPONSE_SCHEMA), id="non-execute"),
        pytest.param(("execute", "init", True, True, WORKER_RESPONSE_SCHEMA), id="wrong-operation"),
        pytest.param(("execute", "train", False, True, WORKER_RESPONSE_SCHEMA), id="not-recorded"),
        pytest.param(
            ("execute", "train", True, False, WORKER_RESPONSE_SCHEMA), id="missing-observer"
        ),
        pytest.param(
            ("execute", "train", True, True, "kamerton.benchmark-worker-response/v2"),
            id="invented-version",
        ),
    ],
)
def test_should_reject_memory_worker_response_when_its_scope_or_required_observation_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, str, bool, bool, str],
) -> None:
    # Given: a synthetic framed reply over the actual exchange validator, without child work.
    kind, operation, streamed, has_memory, schema = case
    client = worker.WorkerClient.__new__(worker.WorkerClient)
    client._process = cast(subprocess.Popen[bytes], SimpleNamespace(poll=lambda: None))
    client._input = io.BytesIO()
    client._bundle_root = tmp_path
    client._stopped_for_fault = False
    response: JsonObject = {"schema": schema, "kind": "executed"}
    if has_memory:
        response["memory_observation"] = MemorySampler(
            sys_root=tmp_path / "no-sys", observe_graphics=False
        ).finish()
    monkeypatch.setattr(
        worker, "read_response", lambda *_args: canonical_json_bytes(response) + b"\n"
    )

    # When: one planted scope/version/observation fault crosses the ordinary worker boundary.
    message = (
        "worker response schema differs"
        if schema != WORKER_RESPONSE_SCHEMA
        else "recorded execution omitted memory"
        if not has_memory
        else "memory worker response scope differs"
    )
    with pytest.raises(BenchmarkError, match=message) as caught:
        client._exchange(
            {
                "kind": kind,
                "operation": operation,
                "stream_states": streamed,
                "work_directory": "samples/control",
            }
        )

    # Then: rejection occurs before a controller-owned memory file can be published.
    assert caught.value.code == "BENCH_WORKER_PROTOCOL"
    assert not memory_path(tmp_path, tmp_path / "samples/control").exists()
