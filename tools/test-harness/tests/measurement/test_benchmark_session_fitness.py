"""Session-start controls, not physical fitness or engine qualification evidence."""

from __future__ import annotations

import copy
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository, healthy_boundary
from benchmark_support import FakeRepository
from kamerton_benchmark.adaptive.adaptive_history import machine_setup_record
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.measurement_cpu import PROCESSOR_WINDOW_LIMIT
from kamerton_benchmark.machine.measurement_fitness import observe_fitness, observe_kfd_clients
from kamerton_benchmark.measurement import measurement_execution
from kamerton_benchmark.measurement.measurement_execution import CellAttempt, CellWork
from kamerton_benchmark.measurement.measurement_report import derive_measurement_report
from kamerton_benchmark.models import BenchmarkPlan, load_plan
from kamerton_benchmark.storage.queue_authority import machine_lock
from kamerton_benchmark.storage.store import FileStore
from supervision.test_benchmark_processor_use import producer_windows

import measurement.test_benchmark_measurement_execution as measurement_fixtures

measured_bundle = measurement_fixtures.measured_bundle


def _cpu_selected_plan(fake: FakeRepository) -> BenchmarkPlan:
    """The synthetic plan with the successor CPU predicate selected instead of load average."""
    original = load_plan(fake.root, fake.plan)
    parameters = copy.deepcopy(require_object(original.measurement_parameters, "parameters"))
    fitness = require_object(parameters["fitness"], "fitness")
    fitness.pop("load_average_1m_max")
    fitness.update(cpu_busy_percent_max="5", cpu_observation_seconds=10)
    return replace(original, measurement_parameters=parameters)


def _run_cell(fake: FakeRepository, plan: BenchmarkPlan, store: FileStore, job_id: str) -> None:
    measurement_execution.run_measurement_cell(
        fake.root, store, CellWork(plan, plan.cells[0]), {"job_id": job_id}, CellAttempt(job_id, {})
    )


def _retained_host(store: FileStore) -> JsonObject:
    files = list(store.work_path.rglob("session-start.json"))
    assert len(files) == 1
    return require_object(load_json(files[0], "retained CPU start")["host"], "host")


def _script_processor_windows(monkeypatch: pytest.MonkeyPatch, busy_percents: list[int]) -> None:
    """The real retry loop observes these windows in order, without sleeping."""
    scripted = iter(producer_windows(busy_percents))
    monkeypatch.setattr(measurement_cpu, "_observe_window", lambda _proc_root: next(scripted))


def test_should_observe_cpu_once_before_build_when_the_cell_uses_successor_fitness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An explicit synthetic future-CPU plan, stopped before any build or timing.
    fake = create_measurement_repository(tmp_path)
    plan = _cpu_selected_plan(fake)
    events: list[str] = []

    def cpu(maximum: Decimal) -> list[JsonObject]:
        events.append(f"cpu_windows_below_{maximum}")
        return producer_windows([1])

    def boundary(*_args: object) -> JsonObject:
        events.append("boundary")
        return healthy_boundary()

    def stop_build(*_args: object, **_kwargs: object) -> None:
        events.append("build")
        raise RuntimeError("TEST_ONLY_BUILD_STOP")

    monkeypatch.setattr(measurement_execution, "observe_processor_use", cpu)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", boundary)
    monkeypatch.setattr(measurement_execution, "prepare_measurement_route", stop_build)
    store = FileStore(fake.root / "build/cpu-start-control")
    try:
        # When: One cell reaches its pre-preparation window, then a cheap ordinary boundary is read.
        with pytest.raises(RuntimeError, match="TEST_ONLY_BUILD_STOP"):
            _run_cell(fake, plan, store, "cpu-start-control")
        measurement_execution.measurement_boundary(plan.cells[0].requested_execution, {}, {})
        # Then: The CPU windows are once per cell, never once per pair boundary.
        assert events == ["cpu_windows_below_5", "boundary", "build", "boundary"]
    finally:
        store.close()


def test_should_admit_on_first_quiet_window_when_earlier_windows_are_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A synthetic successor CPU plan and a host busy for two windows, then quiet.
    fake = create_measurement_repository(tmp_path)
    plan = _cpu_selected_plan(fake)
    _script_processor_windows(monkeypatch, [6, 7, 1])
    monkeypatch.setattr(measurement_fitness, "observe_fitness", lambda *_args: healthy_boundary())

    def stop_build(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("TEST_ONLY_BUILD_STOP")

    monkeypatch.setattr(measurement_execution, "prepare_measurement_route", stop_build)
    store = FileStore(fake.root / "build/cpu-start-wait")
    try:
        # When: The cell attempts admission under the ordinary held-lock seam.
        with pytest.raises(RuntimeError, match="TEST_ONLY_BUILD_STOP"):
            _run_cell(fake, plan, store, "cpu-start-wait")
        # Then: Replay admits the quiet third window, and both busy windows stay in the evidence.
        host = _retained_host(store)
        *waits, deciding = producer_windows([6, 7, 1])
        assert host["processor_use"] == deciding
        assert host["processor_use_waits"] == waits
    finally:
        store.close()


def test_should_retain_every_raw_window_when_cpu_use_refuses_before_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A synthetic successor CPU predicate and a host busy for the whole two-minute limit.
    fake = create_measurement_repository(tmp_path)
    plan = _cpu_selected_plan(fake)
    _script_processor_windows(monkeypatch, [6] * PROCESSOR_WINDOW_LIMIT)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", lambda *_args: healthy_boundary())

    def no_build(*_args: object, **_kwargs: object) -> None:
        pytest.fail("CPU refusal must precede build")

    monkeypatch.setattr(measurement_execution, "prepare_measurement_route", no_build)
    store = FileStore(fake.root / "build/cpu-start-refusal")
    try:
        # When: The cell attempts admission under the ordinary held-lock seam.
        with pytest.raises(BenchmarkError, match="cpu_busy_exceeded") as failure:
            _run_cell(fake, plan, store, "cpu-start-refusal")
        # Then: Typed refusal retains all twelve raw windows, without launching a build or engine.
        assert failure.value.code == "BENCH_MEAS_FITNESS"
        host = _retained_host(store)
        *waits, deciding = producer_windows([6] * PROCESSOR_WINDOW_LIMIT)
        assert host["processor_use"] == deciding
        assert host["processor_use_waits"] == waits
    finally:
        store.close()


def test_should_capture_start_before_build_when_route_preparation_is_untimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a fake registered route with a deliberately stopped build, not a timing run.
    fake = create_measurement_repository(tmp_path)
    plan = load_plan(fake.root, fake.plan)
    events: list[str] = []

    def observe(*_args: object) -> JsonObject:
        events.append("start")
        return healthy_boundary()

    def stop_build(*_args: object, **_kwargs: object) -> None:
        events.append("build")
        raise RuntimeError("TEST_ONLY_BUILD_STOP")

    monkeypatch.setattr(measurement_fitness, "observe_fitness", observe)
    monkeypatch.setattr(measurement_execution, "prepare_measurement_route", stop_build)
    store = FileStore(fake.root / "build/start-control")
    # When: the existing cell runner reaches its untimed build boundary.
    try:
        with pytest.raises(RuntimeError, match="TEST_ONLY_BUILD_STOP"):
            measurement_execution.run_measurement_cell(
                fake.root,
                store,
                CellWork(plan, plan.cells[0]),
                {"job_id": "start-control"},
                CellAttempt("start-control", {}),
            )
    finally:
        store.close()
    # Then: our own build/probe/init cannot precede and contaminate the start observation.
    assert events == ["start", "build"]


def gpu_boundary(*, load: int = 0, busy: int = 0, programs: int = 0) -> JsonObject:
    boundary = healthy_boundary()
    require_object(require_object(boundary["host"], "host")["load"], "load")[
        "load_average_1m_milli"
    ] = load
    boundary["gpu"] = {
        "applicable": True,
        "resolved_device_identity": "TEST_ONLY_GPU",
        "busy_percent": {"value": busy},
        "competing_accelerator_processes": {"value": programs},
    }
    return boundary


@pytest.mark.parametrize(
    "start,activity,expected",
    [
        pytest.param((0, 0), (9000, 100), None, id="own-activity-after-warmups"),
        pytest.param((1501, 0), (0, 0), "fitness_load_exceeded", id="external-start-load"),
        pytest.param((0, 6), (0, 0), "fitness_busy_percent_exceeded", id="external-start-busy"),
    ],
)
def test_should_use_session_start_when_own_work_changes_pair_load_and_busy(
    measured_bundle: Path,
    start: tuple[int, int],
    activity: tuple[int, int],
    expected: str | None,
) -> None:
    # Given: a synthetic projection over a retained fake engine transaction, never qualification.
    raw = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw"))
    previous_start = require_object(raw["session_start"], "session start")
    raw["session_start"] = {
        **gpu_boundary(load=start[0], busy=start[1]),
        "machine": previous_start["machine"],
        "source_checkout": previous_start["source_checkout"],
    }
    metadata = require_object(raw["train_session"], "train_session")
    observations: list[JsonObject] = []
    if isinstance(metadata.get("calibration"), dict):
        observations.append(require_object(metadata["calibration"], "calibration"))
    if isinstance(metadata.get("finish_reference"), list):
        observations.extend(
            require_object(item, "ref")
            for item in require_array(metadata["finish_reference"], "ref")
        )
    observations.extend(
        require_object(value, "interval")
        for value in require_array(metadata["intervals"], "intervals")
    )
    for obs in observations:
        obs["before"] = gpu_boundary(load=activity[0], busy=activity[1])
        obs["after"] = gpu_boundary(load=activity[0], busy=activity[1])
    # When: the ordinary report assesses the stamped start gate and diagnostic interval snapshots.
    report = derive_measurement_report(raw, policy_root=measured_bundle / "route-inputs")
    reason = str(report["reason"])
    # Then: only external pre-start load/busy fires, not our own warmup/prior-interval activity.
    for code in ("fitness_load_exceeded", "fitness_busy_percent_exceeded"):
        assert (code in reason) is (code == expected)


@pytest.mark.parametrize(
    "boundary", [pytest.param("before", id="before"), pytest.param("after", id="after")]
)
def test_should_refuse_other_program_when_either_pair_boundary_has_external_client(
    measured_bundle: Path, boundary: str
) -> None:
    # Given: a synthetic healthy session start and a fake retained transaction.
    raw = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw"))
    previous_start = require_object(raw["session_start"], "session start")
    raw["session_start"] = {
        **gpu_boundary(),
        "machine": previous_start["machine"],
        "source_checkout": previous_start["source_checkout"],
    }
    metadata = require_object(raw["train_session"], "train_session")
    interval = require_object(require_array(metadata["intervals"], "intervals")[0], "interval")
    interval["before"], interval["after"] = gpu_boundary(), gpu_boundary()
    # When: a different program appears at either retained interval boundary.
    interval[boundary] = gpu_boundary(programs=1)
    # Then: ignoring our own load/busy does not waive the other-program requirement.
    assert "fitness_competing_accelerator_processes_exceeded" in str(
        derive_measurement_report(raw, policy_root=measured_bundle / "route-inputs")["reason"]
    )


def test_should_refuse_current_fitness_when_session_start_evidence_is_missing(
    measured_bundle: Path,
) -> None:
    # Given: an old-style raw record whose interval observations are still retained.
    raw = copy.deepcopy(load_json(measured_bundle / "raw.json", "raw"))
    raw.pop("session_start", None)
    # When: the current report requires actual pre-warmup evidence.
    with pytest.raises(BenchmarkError) as caught:
        derive_measurement_report(raw, policy_root=measured_bundle / "route-inputs")
    # Then: interval telemetry is not promoted into a prior session-start qualification.
    assert require_array(
        require_object(raw["train_session"], "train_session")["intervals"], "intervals"
    )
    assert caught.value.code == "BENCH_SCHEMA_TYPE"


def test_should_exclude_observed_own_tree_when_kfd_also_lists_external_process(
    tmp_path: Path,
) -> None:
    # Given: explicit fake kernel client IDs with one known own descendant and one other client.
    clients = tmp_path / "class/kfd/kfd/proc"
    for pid in ("123", "456"):
        (clients / pid).mkdir(parents=True)
    # When: the boundary records accelerator ownership, not heuristic process names.
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("kfd-test", lock_path=gpu_lock):
        observation = observe_kfd_clients(tmp_path, frozenset({123}))
    # Then: own IDs remain disclosed and the unknown external ID is still counted.
    assert observation["value"] == 1
    assert observation["process_ids"] == ["123", "456"]
    assert observation["excluded_own_process_ids"] == ["123"]


@pytest.mark.parametrize(
    "target", (pytest.param("cpu", id="cpu-kernel"), pytest.param("gpu", id="gpu-driver-firmware"))
)
def test_should_keep_existing_fitness_scope_when_unselected_version_files_are_present(
    tmp_path: Path,
    target: str,
) -> None:
    # Given: synthetic proc/sys version files, not an authorization to add fitness readings.
    proc = tmp_path / "proc"
    sys = tmp_path / "sys"
    device = sys / "devices/fake-gpu"
    versions = (
        proc / "sys/kernel/osrelease",
        sys / "module/amdgpu/version",
        device / "vbios_version",
    )
    for path in versions:
        path.parent.mkdir(parents=True)
        path.write_text("TEST_ONLY version\n", encoding="ascii")
    binding: JsonObject = {"gpu_device_path": str(device)}
    # When: existing CPU/GPU observers see changed files outside the selected fitness sensor scope.
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with (
        exclusive_gpu_lease("fitness-scope-test", lock_path=gpu_lock),
        machine_lock(tmp_path / "machine.lock") as lock,
    ):
        previous = observe_fitness(
            {"target_id": target}, binding, lock, sys_root=sys, proc_root=proc
        )
        for path in versions:
            path.write_text("TEST_ONLY changed version\n", encoding="ascii")
        observation = observe_fitness(
            {"target_id": target}, binding, lock, sys_root=sys, proc_root=proc
        )
    # Then: absent existing observations cannot be manufactured into machine-change evidence.
    host = require_object(observation["host"], "host")
    assert all(
        name not in host
        for name in ("kernel_release", "gpu_driver_version", "gpu_firmware_version")
    )
    assert machine_setup_record(observation) == machine_setup_record(previous)
