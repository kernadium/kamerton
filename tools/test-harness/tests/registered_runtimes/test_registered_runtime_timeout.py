"""Untimed public probes inherit their already-admitted ordinary invocation bound."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TypedDict, Unpack

import pytest
from benchmark_registered_runtime_support import registered_repository
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json
from kamerton_benchmark.runtime.interpreted_runtime import query_runtime_identity
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.supervision.worker import WorkerClient
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

registered_source_git = source_git_fixture
_EXISTING_PROBE_TIMEOUT_SECONDS = 90


class ExecuteOptions(TypedDict, total=False):
    measure: bool | None
    deadline_ns: int | None


@pytest.mark.parametrize(
    "timeout",
    [pytest.param(90, id="existing-default"), pytest.param(900, id="approved-invocation-bound")],
)
def test_should_apply_one_bound_when_all_three_public_probe_operations_execute(
    tmp_path: Path, registered_source_git: None, monkeypatch: pytest.MonkeyPatch, timeout: int
) -> None:
    del registered_source_git
    # Given: the existing synthetic executable, with one admitted ordinary invocation bound.
    query, _cell, _producer, identity = registered_repository(tmp_path)
    observed: list[tuple[str, int, int | None]] = []
    original = WorkerClient.execute

    def record(
        self: WorkerClient,
        work_directory: str,
        timeout_seconds: int,
        operation: str = "capabilities",
        **options: Unpack[ExecuteOptions],
    ) -> JsonObject:
        observed.append((operation, timeout_seconds, options.get("deadline_ns")))
        return original(
            self,
            work_directory,
            timeout_seconds,
            operation,
            **options,
        )

    monkeypatch.setattr(WorkerClient, "execute", record)
    # When: actual synthetic init, retained-cache forward and capabilities run untimed.
    actual = query_runtime_identity(replace(query, timeout_seconds=timeout))
    # Then: no separate ninety-second cold-JIT limit overrides the selected plan bound.
    assert actual == identity
    assert [(operation, bound) for operation, bound, _ in observed] == [
        ("init", timeout),
        ("forward", timeout),
        ("capabilities", timeout),
    ]
    assert isinstance(observed[0][2], int)
    assert len({deadline for _, _, deadline in observed}) == 1
    assert (
        RuntimeQuery(
            query.root, query.interpreter, query.engine_id, query.environment
        ).timeout_seconds
        == _EXISTING_PROBE_TIMEOUT_SECONDS
    )


@pytest.mark.parametrize(
    "timeout",
    [
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param(3601, id="above-existing-plan-domain"),
        pytest.param(True, id="boolean-not-count"),
    ],
)
def test_should_refuse_runtime_query_when_invocation_bound_is_outside_plan_domain(
    tmp_path: Path, timeout: int
) -> None:
    # Given: one invalid invocation bound, before any process or GPU acquisition.
    # When: the internal query type admits the same integer domain as ordinary plans.
    with pytest.raises(BenchmarkError) as failure:
        RuntimeQuery(tmp_path, Path("/bin/true"), "julia", {}, timeout_seconds=timeout)
    # Then: bad bounds refuse without widening a plan or silently falling back to ninety seconds.
    assert failure.value.code == "BENCH_SCHEMA_TYPE"


def test_should_timeout_and_clean_actual_child_when_public_probe_bound_expires(
    tmp_path: Path, registered_source_git: None
) -> None:
    del registered_source_git
    # Given: a real synthetic child sleeps beyond one shared init/forward/capabilities budget.
    query, _cell, _producer, _identity = registered_repository(tmp_path)
    directory = query.root / "build/timed-probe"
    pid_file = query.root / "build/sleeping-child.pid"
    query = replace(
        query,
        log_directory=directory,
        timeout_seconds=3,
        environment=query.environment | {"FAKE_PROBE_SLEEP": "10", "FAKE_PROBE_PID": str(pid_file)},
    )
    # When: the existing worker wall limit terminates the actual forward process.
    with pytest.raises(BenchmarkError) as failure:
        query_runtime_identity(query)
    response = load_json(directory / "forward/worker-response.json", "timeout response")
    # Then: terminal timeout and cleanup are retained, no runtime tuple is published.
    assert failure.value.code == "BENCH_RUNTIME_PROBE_TIMEOUT"
    receipt = load_json(directory / "probe-timeout.json", "probe timeout")
    assert receipt["code"] == failure.value.code
    assert receipt["expired_step"] == "forward"
    assert isinstance(receipt["duration_seconds"], (int, float))
    assert receipt["duration_seconds"] >= query.timeout_seconds
    assert "deadline_ns" not in receipt
    assert response["status"] == "timed_out"
    assert response["descendant_cleanup_status"] == "linux_subreaper_procfs_no_survivor_observed"
    assert not Path("/proc", pid_file.read_text(encoding="utf-8")).exists()
    assert not (directory / "runtime-identity.json").exists()


@pytest.mark.parametrize(
    "expired_step",
    [
        pytest.param("init", id="before-init"),
        pytest.param("forward", id="before-forward"),
        pytest.param("capabilities", id="before-capabilities"),
    ],
)
def test_should_retain_typed_timeout_when_shared_probe_deadline_expires_before_dispatch(
    tmp_path: Path,
    registered_source_git: None,
    monkeypatch: pytest.MonkeyPatch,
    expired_step: str,
) -> None:
    del registered_source_git
    # Given: the shared budget expires before the selected ordinary operation starts.
    query, _cell, _producer, _identity = registered_repository(tmp_path)
    directory = query.root / "build/expired-before-forward"
    original = WorkerClient.execute

    def expire(
        self: WorkerClient,
        work_directory: str,
        timeout_seconds: int,
        operation: str = "capabilities",
        **options: Unpack[ExecuteOptions],
    ) -> JsonObject:
        if operation == expired_step:
            options["deadline_ns"] = 0
        return original(self, work_directory, timeout_seconds, operation, **options)

    monkeypatch.setattr(WorkerClient, "execute", expire)
    # When: the real worker deadline guard refuses without launching that operation.
    with pytest.raises(BenchmarkError) as failure:
        query_runtime_identity(replace(query, log_directory=directory))
    # Then: a typed probe timeout is retained, not an adaptive-plan error or fake response.
    assert failure.value.code == "BENCH_RUNTIME_PROBE_TIMEOUT"
    receipt = load_json(directory / "probe-timeout.json", "probe timeout")
    assert receipt["code"] == failure.value.code
    assert receipt["timeout_seconds"] == query.timeout_seconds
    assert receipt["expired_step"] == expired_step
    assert isinstance(receipt["duration_seconds"], (int, float))
    assert receipt["duration_seconds"] >= 0
    assert "deadline_ns" not in receipt
    work = "preparation" if expired_step == "init" else expired_step
    assert not (directory / work / "worker-response.json").exists()
    assert not (directory / "runtime-identity.json").exists()
