"""Tests proving soak teardown and BENCH_DESCENDANT_CLEANUP propagation over WorkerClient."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.soak import (
    EngineSoakDriver,
    SoakDriverOptions,
    SoakSettings,
    run_soak_session,
    soak_route_spec,
)
from kamerton_benchmark.supervision.worker import WorkerClient

from .soak_fake_engine_support import REPO_ROOT, fake_launch, write_fake_engine

_CLEANUP_MSG = (
    "engine processes did not exit after stop; locks kept held and run ended; a person is needed"
)


@pytest.fixture(autouse=True)
def _private_gpu_lease(tmp_path: Path) -> Iterator[None]:
    gpu_lock = tmp_path / "soak-teardown-gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("soak-teardown-unit-test", lock_path=gpu_lock):
        yield


def test_should_reap_child_and_close_worker_when_ready_stalls_during_open(
    tmp_path: Path,
) -> None:
    # Given: a fake engine that stalls indefinitely before sending READY
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")

    # When: opening EngineSoakDriver with a 1 s OPEN timeout
    with pytest.raises(BenchmarkError) as caught:
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / "ready-stall",
            options=SoakDriverOptions(
                launch=fake_launch(script, mode="ready-stall"),
                cycle_batches=2,
                command_timeout_seconds=1,
            ),
        )

    # Then: worker times out cleanly, reaps the stalled child, and surfaces BENCH_SESSION_TIMEOUT
    assert caught.value.code == "BENCH_SESSION_TIMEOUT"


def test_should_report_failed_soak_not_cleanup_error_when_engine_exits_uncleanly(
    tmp_path: Path,
) -> None:
    # Given: a fake engine that exits with code 3 mid-RUN while its children exit cleanly
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    now_ns = [1_000_000_000]

    def ticking_clock() -> int:
        now_ns[0] += 500_000_000
        return now_ns[0]

    # When: running the soak session through run_soak_session
    with EngineSoakDriver(
        REPO_ROOT,
        route,
        tmp_path / "crash-run",
        options=SoakDriverOptions(launch=fake_launch(script, mode="crash-run"), cycle_batches=2),
    ) as drv:
        report = run_soak_session(
            route,
            drv,
            SoakSettings(warmup_seconds=1, measured_seconds=1, minute_interval_seconds=1),
            clock_ns=ticking_clock,
        )

    # Then: clean teardown of an unclean exit produces a failed soak report, not operator hold
    assert report["status"] == "failed"
    assert any(
        "crash:BenchmarkError:" in str(item)
        for item in require_array(report["hard_failures"], "hard_failures")
    )


def test_should_reap_live_engine_when_explicit_close_aborts_open_session(tmp_path: Path) -> None:
    # Given: an open EngineSoakDriver with a live supervised engine process
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    drv = EngineSoakDriver(
        REPO_ROOT,
        route,
        tmp_path / "explicit-close",
        options=SoakDriverOptions(launch=fake_launch(script), cycle_batches=2),
    )
    child_pid = next(iter(drv.pids()))

    # When: closing the driver explicitly without finishing the session
    drv.close()

    # Then: OrdinarySessionClient abort + WorkerClient stop reap the live engine cleanly
    assert drv.pids() == set()
    assert child_pid > 0 and not Path(f"/proc/{child_pid}").exists()


def test_should_propagate_cleanup_error_when_worker_reports_surviving_descendants_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an open EngineSoakDriver whose session abort observes surviving descendants
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    real_exchange = WorkerClient._exchange

    def _inject_abort_cleanup(self: WorkerClient, request: JsonObject) -> JsonObject:
        response = real_exchange(self, request)
        if request.get("kind") == "session" and request.get("command") == "abort":
            raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", _CLEANUP_MSG)
        return response

    monkeypatch.setattr(WorkerClient, "_exchange", _inject_abort_cleanup)

    # When: exiting the context manager while abort cleanup reports surviving descendants
    with (
        pytest.raises(BenchmarkError, match="a person is needed") as caught,
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / "abort-cleanup",
            options=SoakDriverOptions(launch=fake_launch(script), cycle_batches=2),
        ) as drv,
    ):
        child_pid = next(iter(drv.pids()))
        raise RuntimeError("caller interrupted")

    # Then: BENCH_DESCENDANT_CLEANUP propagates as primary error chaining the caller error
    assert caught.value.code == "BENCH_DESCENDANT_CLEANUP"
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "caller interrupted" in str(caught.value.__cause__)
    assert not Path(f"/proc/{child_pid}").exists()


def test_should_propagate_cleanup_error_when_run_soak_session_finish_observes_survivors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a soak session whose FINISH command returns BENCH_DESCENDANT_CLEANUP from the worker
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    now_ns = [1_000_000_000]
    real_exchange = WorkerClient._exchange

    def ticking_clock() -> int:
        now_ns[0] += 500_000_000
        return now_ns[0]

    def _inject_finish_cleanup(self: WorkerClient, request: JsonObject) -> JsonObject:
        response = real_exchange(self, request)
        if request.get("kind") == "session" and request.get("command") == "finish":
            raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", _CLEANUP_MSG)
        return response

    monkeypatch.setattr(WorkerClient, "_exchange", _inject_finish_cleanup)

    # When: run_soak_session reaches FINISH and worker reports surviving descendants
    with (
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / "runner-finish-nonclean",
            options=SoakDriverOptions(launch=fake_launch(script), cycle_batches=2),
        ) as drv,
        pytest.raises(BenchmarkError, match="a person is needed") as caught,
    ):
        run_soak_session(
            route,
            drv,
            SoakSettings(warmup_seconds=1, measured_seconds=1, minute_interval_seconds=1),
            clock_ns=ticking_clock,
        )

    # Then: run_soak_session propagates BENCH_DESCENDANT_CLEANUP instead of converting to crash text
    assert caught.value.code == "BENCH_DESCENDANT_CLEANUP"


def test_should_propagate_cleanup_error_when_run_soak_session_replay_observes_survivors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a soak session whose main run succeeds, then warmup replay hits surviving descendants
    script = write_fake_engine(tmp_path / "fake_engine")
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    now_ns = [1_000_000_000]
    real_exchange = WorkerClient._exchange
    in_replay = [False]

    def ticking_clock() -> int:
        now_ns[0] += 500_000_000
        return now_ns[0]

    def _inject_replay_cleanup(self: WorkerClient, request: JsonObject) -> JsonObject:
        if request.get("kind") == "session" and request.get("work_directory") == "warmup_replay":
            in_replay[0] = True
        response = real_exchange(self, request)
        if (
            in_replay[0]
            and response.get("kind") == "session_terminal"
            and response.get("code") == "BENCH_SESSION_TIMEOUT"
        ):
            raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", _CLEANUP_MSG) from BenchmarkError(
                "BENCH_SESSION_TIMEOUT", str(response.get("message", "replay timeout"))
            )
        return response

    monkeypatch.setattr(WorkerClient, "_exchange", _inject_replay_cleanup)

    # When: running the full soak through run_soak_session into the stalling replay teardown
    with (
        pytest.raises(BenchmarkError, match="a person is needed") as caught,
        EngineSoakDriver(
            REPO_ROOT,
            route,
            tmp_path / "runner-replay-nonclean",
            options=SoakDriverOptions(
                launch=fake_launch(script, mode="replay-stall"),
                cycle_batches=2,
                command_timeout_seconds=5,
                step_timeout_seconds=1,
            ),
        ) as drv,
    ):
        run_soak_session(
            route,
            drv,
            SoakSettings(warmup_seconds=1, measured_seconds=1, minute_interval_seconds=1),
            clock_ns=ticking_clock,
        )

    # Then: run_soak_session preserves BENCH_DESCENDANT_CLEANUP and chains the replay timeout
    assert caught.value.code == "BENCH_DESCENDANT_CLEANUP"
    assert isinstance(caught.value.__cause__, BenchmarkError)
    assert caught.value.__cause__.code == "BENCH_SESSION_TIMEOUT"
