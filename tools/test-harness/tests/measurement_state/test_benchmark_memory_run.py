"""Synthetic scheduling controls, not an engine memory or timing observation."""

from __future__ import annotations

import os
import shlex
import sys
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_adaptive_worker_support import create_initial_states
from benchmark_measurement_support import create_measurement_repository
from forward_session.support import time_budget_parameters
from kamerton_benchmark.adaptive.adaptive_collection import AdaptiveLimitError
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_memory import (
    MEMORY_POSITION,
    observer_qualification_failures,
    unavailable_memory_record,
)
from kamerton_benchmark.measurement import measurement_memory_run as memory_run
from kamerton_benchmark.measurement import measurement_replay as replay
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_parameters import STATE_RECORDS_MODE
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan, load_plan
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import LaunchBinding, WorkerClient
from kamerton_benchmark.tuning.tuning_plan import invocation_context
from tuning.test_tuning_comparison_integration import tuning_configuration

_DEADLINE_NS = 123


def _context(root: Path, store: FileStore) -> MeasurementContext:
    bundle = store.create_directory(Path("work/point"))
    parameters = time_budget_parameters()
    parameters["state_retention"] = STATE_RECORDS_MODE
    return MeasurementContext(
        root=root,
        store=store,
        bundle=bundle,
        plan=cast(BenchmarkPlan, SimpleNamespace(measurement_parameters=parameters)),
        cell=cast(BenchmarkCell, SimpleNamespace(requested_execution={})),
        profile={},
        expected=dict.fromkeys(
            ("cell_id", "job_id", "plan_sha256", "result_identity"), "TEST_ONLY"
        ),
        binding={},
        lock=None,
        worker=cast(WorkerClient, object()),
        attempt_id="TEST_ONLY",
        deadline_ns=_DEADLINE_NS,
    )


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            BenchmarkError("BENCH_ENGINE_EXIT", "ordinary failed memory work"),
            id="ordinary-exit-unavailable",
        ),
        pytest.param(
            BenchmarkError("BENCH_MEAS_FITNESS", "machine changed"), id="machine-hard-failure"
        ),
        pytest.param(
            BenchmarkError("BENCH_COMPARISON_SOURCE", "source changed"), id="identity-hard-failure"
        ),
        pytest.param(
            BenchmarkError("BENCH_TRAIN_ARTIFACT", "state bytes changed"),
            id="provenance-hard-failure",
        ),
        pytest.param(AdaptiveLimitError("wall_time_seconds"), id="whole-wall-stays-inconclusive"),
    ],
)
def test_should_distinguish_ordinary_memory_failure_when_tuning_machine_and_identity_stay_hard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    # Given: completed score markers and one controlled later untimed failure.
    observations: JsonObject = {
        "pairs": [{"TEST_ONLY": "retained completed score"}],
        "tuning": {
            "context": invocation_context(
                {"tuning": tuning_configuration()}, ("arm_memory", 32, "baseline"), _DEADLINE_NS, 0
            ),
            "one_step_identity": None,
        },
    }

    def fail(
        context: MeasurementContext,
        scope: JsonObject,
        position: JsonObject,
        _count: int,
        *,
        measure: bool,
    ) -> JsonObject:
        assert measure is False and context.deadline_ns == _DEADLINE_NS
        if isinstance(error, BenchmarkError) and error.code == "BENCH_ENGINE_EXIT":
            context.store.create_once_json(
                context.bundle
                / "samples"
                / derived_sample_id(scope, position)
                / "state-record.json",
                {"memory": unavailable_memory_record("unknown")},
            )
        raise error

    monkeypatch.setattr(memory_run, "run_measurement_sample", fail)
    with closing(FileStore(tmp_path / "store")) as store:
        context = _context(tmp_path, store)
        # When: the unchanged ordinary collector sees a failure at the comparison memory phase.
        if isinstance(error, BenchmarkError) and error.code == "BENCH_ENGINE_EXIT":
            memory_run.collect_memory_run(context, observations)
            assert (
                require_object(observations["memory_run"], "ordinary outcome")["status"] == "failed"
            )
        else:
            with pytest.raises(type(error)) as caught:
                memory_run.collect_memory_run(context, observations)
            assert caught.value is error and "memory_run" not in observations
    # Then: no hard failure/wall bound is converted to an optional observer failure or new score.
    assert observations["pairs"] == [{"TEST_ONLY": "retained completed score"}]


def test_should_schedule_one_untimed_run_when_timed_memory_samples_are_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: completed synthetic timed observations and the selected frozen count.
    observations: JsonObject = {
        "pairs": [{"TEST_ONLY": "completed-timing"}],
        "forward_session": {
            "policy": "session_time_budget",
            "frozen": {"counts": {"measured_work_count": 4}},
        },
    }
    calls: list[tuple[JsonObject, int, bool]] = []

    def execute(
        context: MeasurementContext,
        _scope: JsonObject,
        position: JsonObject,
        count: int,
        *,
        measure: bool,
    ) -> JsonObject:
        assert context.deadline_ns is None and observations["pairs"]
        calls.append((position, count, measure))
        return {
            "TEST_ONLY": "untimed-result",
            "duration_ns": None,
            "memory": unavailable_memory_record("unknown"),
        }

    monkeypatch.setattr(memory_run, "run_measurement_sample", execute)
    with closing(FileStore(tmp_path / "store")) as store:
        context = _context(tmp_path, store)

        # When: the real post-timing coordinator schedules its separate ordinary sample.
        memory_run.collect_memory_run(context, observations)

    # Then: one untimed run uses the frozen longer count; no timed observations are replaced.
    assert calls == [(MEMORY_POSITION, 4, False)]
    assert observations["pairs"] == [{"TEST_ONLY": "completed-timing"}]

    assert observer_qualification_failures(observations) == [
        "energy_observer_implementation_missing"
    ]
    run = require_object(observations["memory_run"], "memory run")
    assert run["status"] == "succeeded" and run["error"] is None


def test_should_retain_memory_failure_when_the_separate_ordinary_run_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: completed timed observations and a typed failure in the later memory-only run.
    observations: JsonObject = {
        "pairs": [{"TEST_ONLY": "completed-timing"}],
        "forward_session": {"policy": "session_time_budget", "frozen": None},
    }

    def fail(
        context: MeasurementContext,
        scope: JsonObject,
        position: JsonObject,
        _count: int,
        *,
        measure: bool,
    ) -> JsonObject:
        assert measure is False
        context.store.create_once_json(
            context.bundle / "samples" / derived_sample_id(scope, position) / "state-record.json",
            {"memory": unavailable_memory_record("unknown")},
        )
        raise BenchmarkError("BENCH_TRAIN_EXIT", "TEST_ONLY failed memory invocation")

    monkeypatch.setattr(memory_run, "run_measurement_sample", fail)
    with closing(FileStore(tmp_path / "store")) as store:
        context = _context(tmp_path, store)

        # When: the memory coordinator retains the later typed invocation outcome.
        memory_run.collect_memory_run(context, observations)

    # Then: the failure stays explicit, with no replacement or rescue of timed samples.
    run = require_object(observations["memory_run"], "memory run")
    assert run["status"] == "failed" and run["sample"] is None
    assert run["error"] == {
        "code": "BENCH_TRAIN_EXIT",
        "message": "TEST_ONLY failed memory invocation",
    }
    assert observations["pairs"] == [{"TEST_ONLY": "completed-timing"}]
    assert observer_qualification_failures(observations) == [
        "energy_observer_implementation_missing",
        "untimed_memory_run_failed",
    ]


def test_should_propagate_cancellation_when_the_post_timing_attempt_is_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: completed timing and an ordinary cancellation at the next memory attempt.
    observations: JsonObject = {
        "pairs": [{"TEST_ONLY": "completed-timing"}],
        "forward_session": {"policy": "session_time_budget", "frozen": None},
    }

    def cancel(*_args: object, **_kwargs: object) -> JsonObject:
        raise BenchmarkError("BENCH_CANCELLED", "TEST_ONLY cancelled job")

    monkeypatch.setattr(memory_run, "run_measurement_sample", cancel)
    with closing(FileStore(tmp_path / "store")) as store:
        context = _context(tmp_path, store)

        # When: the existing coordinator sees the typed cancellation.
        with pytest.raises(BenchmarkError) as caught:
            memory_run.collect_memory_run(context, observations)

    # Then: cancellation is not disguised as an optional failed observer or published success.
    assert caught.value.code == "BENCH_CANCELLED" and "memory_run" not in observations
    assert observations["pairs"] == [{"TEST_ONLY": "completed-timing"}]


@pytest.mark.parametrize(
    "mutation,message",
    [
        pytest.param("valid", None, id="unmutated-envelope-accepted"),
        pytest.param("count", "untimed memory position or count differs", id="wrong-longer-count"),
        pytest.param(
            "position", "untimed memory position or count differs", id="not-post-timing-position"
        ),
        pytest.param(
            "retention", "memory run requires records-only custody", id="not-records-only"
        ),
        pytest.param("duplicate", "untimed sample duplicated memory", id="duplicated-memory"),
    ],
)
def test_should_enforce_memory_run_scope_when_one_retained_binding_is_selected(
    tmp_path: Path,
    mutation: str,
    message: str | None,
) -> None:
    # Given: an unmutated synthetic envelope or exactly one planted invalid scope binding.
    raw: JsonObject = {
        "measurement_parameters": {
            "measurement_basis": SESSION_BASIS,
            "inference_cycle_length": 2,
            "state_retention": STATE_RECORDS_MODE,
        },
        "forward_session": {"policy": "session_time_budget", "frozen": None},
        "memory_run": {
            "position": dict(MEMORY_POSITION),
            "step_count": 2,
            "status": "succeeded",
            "sample": {},
            "memory": {},
            "error": None,
        },
    }
    run = require_object(raw["memory_run"], "run")
    if mutation == "count":
        run["step_count"] = 4
    elif mutation == "position":
        require_object(run["position"], "position")["arm"] = "A"
    elif mutation == "retention":
        require_object(raw["measurement_parameters"], "parameters").pop("state_retention")
    elif mutation == "duplicate":
        require_object(run["sample"], "sample")["memory"] = {}
    context = replay.ReplayContext(tmp_path, raw, {}, {}, {}, set())
    verified_counts: list[int] = []

    # When: the real memory-run replay checks that envelope before consuming a sample.
    with pytest.raises(BenchmarkError, match=message) if message else nullcontext() as caught:
        memory_run.verify_memory_run(
            context,
            lambda _sample, _position, count: verified_counts.append(count),
            lambda *_args: None,
        )

    # Then: the base reaches sample verification; each corrupted binding hits its named refusal.
    if message is None:
        assert verified_counts == [2]
    else:
        assert caught is not None and caught.value.code == "BENCH_MEMORY_RECORD"
        assert not verified_counts


def test_should_set_memory_run_timeout_when_explicit_timeouts_give_no_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a time-budget session declaring explicit timeouts with memory_run_timeout=45s.
    observations: JsonObject = {
        "forward_session": {"policy": "session_time_budget", "frozen": None}
    }
    seen: list[tuple[int, int | None]] = []

    def capture_sample(
        context: MeasurementContext,
        _scope: JsonObject,
        _position: JsonObject,
        _count: int,
        *,
        measure: bool,
    ) -> JsonObject:
        assert measure is False
        seen.append((context.cell.timeout_seconds, context.deadline_ns))
        return {
            "TEST_ONLY": "untimed-result",
            "duration_ns": None,
            "memory": unavailable_memory_record("unknown"),
        }

    monkeypatch.setattr(memory_run, "run_measurement_sample", capture_sample)
    with closing(FileStore(tmp_path / "store")) as store:
        base = _context(tmp_path, store)
        context = replace(
            base,
            plan=cast(
                BenchmarkPlan,
                SimpleNamespace(
                    measurement_parameters={
                        "measurement_basis": SESSION_BASIS,
                        "inference_cycle_length": 1,
                        "session_time_budget": {"seconds": 60, "warmups": 1, "change": None},
                        "timeouts": {
                            "build_timeout_seconds": 120,
                            "preparation_timeout_seconds": 90,
                            "memory_run_timeout_seconds": 45,
                        },
                    }
                ),
            ),
            cell=BenchmarkCell(
                cell_id="cell-one",
                engine_id="python_jax",
                backend_id="cpu",
                profile_id="profile-one",
                phase_id=SESSION_BASIS,
                operation="forward",
                requested_execution={},
                estimated_memory_bytes=1024,
                timeout_seconds=1800,
                iteration_batch_size=1,
            ),
            deadline_ns=999,
        )
        # When: scheduling the separate untimed memory run.
        memory_run.collect_memory_run(context, observations)

    # Then: cell.timeout_seconds uses memory_run_timeout_seconds=45 and deadline_ns is cleared.
    assert seen == [(45, None)]


def test_should_record_bench_engine_timeout_when_untimed_memory_run_exceeds_memory_timeout(
    tmp_path: Path,
) -> None:
    # Given: a real measurement repository and slow child executable with memory_run_timeout=1s.
    control = create_measurement_repository(tmp_path)
    plan = load_plan(control.root, control.plan)
    cell = replace(plan.cells[0], timeout_seconds=1800)
    parameters: JsonObject = {
        **time_budget_parameters(),
        "state_retention": STATE_RECORDS_MODE,
        "timeouts": {
            "build_timeout_seconds": 120,
            "preparation_timeout_seconds": 90,
            "memory_run_timeout_seconds": 1,
        },
    }
    profile = load_json(
        control.root / str(require_object(cell.training_profile, "profile")["path"]),
        "profile",
    )
    launcher = tmp_path / "slow-memory-worker"
    payload = (
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -c 'import time; time.sleep(2)'\n"
    ).encode()
    launcher.write_bytes(payload)
    launcher.chmod(0o755)
    observations: JsonObject = {
        "forward_session": {"policy": "session_time_budget", "frozen": None}
    }
    descriptor = os.open(launcher, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        with closing(FileStore(control.root / "build/memory-timeout-store")) as store:
            added_job, _created = store.add_job(
                plan, expected_revision=0, client_request_id="memory-timeout"
            )
            job_id = str(added_job["job_id"])
            bundle = store.create_work_directory(job_id, cell.cell_id)
            create_initial_states(store, bundle)
            with WorkerClient.for_route(
                descriptor,
                sha256_bytes(payload),
                bundle,
                LaunchBinding("dotnet_educational", (str(launcher),), None),
            ) as worker:
                context = MeasurementContext(
                    root=control.root,
                    store=store,
                    bundle=bundle,
                    plan=replace(plan, measurement_parameters=parameters),
                    cell=cell,
                    profile=profile,
                    expected={
                        "cell_id": cell.cell_id,
                        "job_id": job_id,
                        "plan_sha256": plan.source_sha256,
                        "result_identity": "TEST_ONLY",
                    },
                    binding={},
                    lock=None,
                    worker=worker,
                    attempt_id="TEST_ONLY",
                    deadline_ns=1,
                )
                # When: running the real untimed memory sample with an expired wall deadline=1ns.
                memory_run.collect_memory_run(context, observations)
    finally:
        os.close(descriptor)

    # Then: WorkerClient enforces memory_run_timeout_seconds=1 -> BENCH_ENGINE_TIMEOUT recorded.
    run = require_object(observations["memory_run"], "memory run")
    assert run["status"] == "failed" and run["sample"] is None
    assert require_object(run["error"], "error")["code"] == "BENCH_ENGINE_TIMEOUT"
