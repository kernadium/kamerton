"""Separate declared non-collection phase timeout controls across build and preparation."""

from __future__ import annotations

import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from benchmark_measurement_support import (
    create_measurement_repository,
    measurement_parameters,
)
from forward_session.support import time_budget_parameters
from kamerton_benchmark.jsonio import BenchmarkError, load_json
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_admission import query_capabilities
from kamerton_benchmark.measurement.measurement_inputs import (
    retain_route_inputs,
    verify_route_inputs,
)
from kamerton_benchmark.measurement.measurement_parameters import (
    STATE_RECORDS_MODE,
    validate_measurement_parameters,
)
from kamerton_benchmark.measurement.measurement_timeouts import explicit_timeout_seconds
from kamerton_benchmark.measurement.measurement_work import (
    PreparationContext,
    StorageContext,
    prepare_workload,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient

from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

located_source_git = source_git_fixture


class _RecordedProbeStopError(Exception):
    pass


def test_should_enforce_separate_build_and_preparation_timeouts_when_route_and_replay_run(
    tmp_path: Path, located_source_git: None
) -> None:
    del located_source_git
    # Given: a registered measurement repository whose build gate is committed cleanly in git.
    build_timeout = 77
    prep_timeout = 55
    other_build_timeout = 88
    control = create_measurement_repository(tmp_path)
    cell = replace(
        load_plan(control.root, control.plan).cells[0],
        build_timeout_seconds=build_timeout,
        preparation_timeout_seconds=prep_timeout,
    )
    with closing(FileStore(control.root / "build/store")) as store:
        bundle = store.create_work_directory("job-timeout", cell.cell_id)
        # When: preparing the route with distinct build_timeout_seconds and cell.timeout_seconds.
        route = measurement_routes.prepare_measurement_route(
            control.root,
            cell,
            bundle / "build-logs",
            measured=False,
            storage_owner=store,
        )
        try:
            command = load_json(
                bundle / "build-logs/0000/command.json", "build command", canonical=True
            )
            # Then: build command, retained replay match 77s, and mismatched timeout refuses.
            assert command["timeout_seconds"] == build_timeout
            retain_route_inputs(control.root, StorageContext(store, bundle), route.binding)
            verify_route_inputs(bundle, route.binding, cell, measured=False)
            with pytest.raises(BenchmarkError) as mismatch:
                verify_route_inputs(
                    bundle,
                    route.binding,
                    replace(cell, build_timeout_seconds=other_build_timeout),
                    measured=False,
                )
            assert mismatch.value.code == "BENCH_ENGINE_BUILD"
        finally:
            os.close(route.executable_fd)


def test_should_propagate_preparation_timeout_when_init_and_capabilities_probes_run(
    tmp_path: Path,
) -> None:
    # Given: a BenchmarkCell whose cell timeout differs from its preparation timeout.
    control = create_measurement_repository(tmp_path)
    prep_timeout = 55
    cell = replace(
        load_plan(control.root, control.plan).cells[0],
        timeout_seconds=1800,
        build_timeout_seconds=77,
        preparation_timeout_seconds=prep_timeout,
    )
    seen: list[tuple[str, int, str]] = []

    class _RecordingWorker:
        def execute(
            self,
            directory: str,
            timeout_seconds: int,
            operation: str,
            **_kwargs: object,
        ) -> object:
            seen.append((directory, timeout_seconds, operation))
            raise _RecordedProbeStopError

    worker = cast(WorkerClient, _RecordingWorker())
    parameters = measurement_parameters(tmp_path / "machine.lock") | {
        "state_retention": STATE_RECORDS_MODE
    }
    # When: the init preparation and the capability probe each run against the recording worker.
    with closing(FileStore(tmp_path / "store")) as store:
        bundle = store.create_work_directory("job-prep", cell.cell_id)
        with pytest.raises(_RecordedProbeStopError):
            prepare_workload(
                control.root,
                StorageContext(store, bundle),
                cell,
                PreparationContext(worker, parameters),
            )
        with pytest.raises(_RecordedProbeStopError):
            query_capabilities(
                StorageContext(store, bundle),
                cell,
                worker,
                {"synthetic": True},
                None,
            )
    # Then: both init preparation and capability probing honor preparation_timeout_seconds.
    assert seen == [
        ("preparation", prep_timeout, "init"),
        ("capabilities", prep_timeout, "capabilities"),
    ]


def test_should_refuse_phase_timeouts_when_measurement_basis_or_values_are_invalid() -> None:
    # Given: an unknown basis carrying timeouts, and a time-budget plan with an invalid timeout.
    unknown_basis = time_budget_parameters() | {
        "measurement_basis": "unknown_forward_basis_v0",
        "timeouts": {
            "build_timeout_seconds": 120,
            "preparation_timeout_seconds": 90,
            "memory_run_timeout_seconds": 45,
        },
    }
    invalid_timeout = time_budget_parameters() | {
        "timeouts": {
            "build_timeout_seconds": 0,
            "preparation_timeout_seconds": 90,
            "memory_run_timeout_seconds": 45,
        }
    }
    # When: the parameters are validated.
    with pytest.raises(BenchmarkError) as basis_error:
        validate_measurement_parameters(unknown_basis)
    with pytest.raises(BenchmarkError) as timeout_error:
        validate_measurement_parameters(invalid_timeout)

    # Then: unknown bases refuse with BENCH_MEAS_PHASE and invalid timeouts with BENCH_SCHEMA_TYPE.
    assert basis_error.value.code == "BENCH_MEAS_PHASE"
    assert timeout_error.value.code == "BENCH_SCHEMA_TYPE"


def test_should_refuse_explicit_timeout_lookup_when_timeouts_are_missing(
    tmp_path: Path,
) -> None:
    # Given: time-budget-shaped parameters missing the explicit timeouts object.
    parameters = measurement_parameters(tmp_path / "machine.lock")

    # When: explicit_timeout_seconds looks up the preparation timeout.
    with pytest.raises(BenchmarkError, match="missing explicit timeouts") as caught:
        explicit_timeout_seconds(parameters, "preparation_timeout_seconds")

    # Then: it refuses rather than substituting a fallback.
    assert caught.value.code == "BENCH_MEAS_PARAMETERS"
