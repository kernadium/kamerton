"""Boundary checks for standalone CPU build: duration export, real success, refusals, registry."""

from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark import cli as benchmark_cli
from kamerton_benchmark.forward_diagnostics import diagnostic_plan
from kamerton_benchmark.forward_session import plan_preparation, runtime_observation
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.time_budget import TIME_BUDGET_MEMBER
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.learning import route_cells as learning_route_cells
from kamerton_benchmark.learning.route_discovery import (
    discover_registered_routes,
    select_learning_routes,
)
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.publication.run_duration_export import sanitize_run_duration_summary
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner.runner import RouteRunOptions, run_routes
from kamerton_benchmark.route_runner.summary import SUMMARY_FILENAME
from kamerton_benchmark.runtime.standalone_cpu_build import (
    ROCM_REQUIRED_ENGINES,
    STANDALONE_CPU_BUILD_FIELD,
)
from kamerton_benchmark.storage.store import FileStore

_ROOT = Path(__file__).resolve().parents[4]


def _execution_from_plan(plan_name: str) -> JsonObject:
    document = json.loads((_ROOT / "benchmarks/plans" / f"{plan_name}.json").read_bytes())
    return cast(JsonObject, document["requested_execution"])


def test_should_refuse_standalone_cpu_entries_when_exporting_run_durations() -> None:
    # Given: ordinary and standalone-marked run_routes duration summaries.
    ordinary_summary: JsonObject = {
        "schema": "kamerton.route-run-summary/v1",
        "kind": "run_routes",
        "dry_run": False,
        "wall_duration_ns": 5_000,
        "routes": [
            {"route_id": "mojo-cpu", "status": "succeeded", "wall_duration_ns": 2_000},
        ],
    }
    standalone_summary: JsonObject = {
        "schema": "kamerton.route-run-summary/v1",
        "kind": "run_routes",
        "dry_run": False,
        "wall_duration_ns": 5_000,
        "routes": [
            {
                "route_id": "mojo-cpu",
                "status": "succeeded",
                "wall_duration_ns": 2_000,
                STANDALONE_CPU_BUILD_FIELD: True,
            },
        ],
    }
    # When: sanitizing clean vs standalone-marked summaries for duration export.
    exported = sanitize_run_duration_summary(ordinary_summary)
    # Then: clean durations export while standalone CPU entries are refused as non-publishable.
    assert exported["kind"] == "run_routes"
    with pytest.raises(BenchmarkError, match="--standalone-cpu-build") as export_error:
        sanitize_run_duration_summary(standalone_summary)
    assert export_error.value.code == "BENCH_PUBLICATION_INELIGIBLE"


def test_should_mark_successful_real_run_routes_entry_when_standalone_cpu_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real (non-dry-run) run_routes invocation whose route execution succeeds.
    monkeypatch.setattr(
        route_runner,
        "_prepare_and_measure_route",
        lambda *_args, **_kwargs: ("succeeded", {"job_id": "job-standalone-ok"}),
    )
    lock_path = (tmp_path / "machine.lock").resolve()
    bench_root = _ROOT / "build/benchmark"
    bench_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bench_root, prefix="standalone-success-") as owned:
        state_root = Path(owned) / "state"
        # When: run_routes executes mojo-cpu with --standalone-cpu-build and succeeds.
        with closing(FileStore(state_root)) as store:
            summary = run_routes(
                _ROOT,
                store,
                RouteRunOptions(
                    lock_path=lock_path,
                    routes=("mojo-cpu",),
                    deferred_retries=False,
                    standalone_cpu_build=True,
                ),
            )
        persisted = load_json(state_root / SUMMARY_FILENAME, "persisted summary")
        entry = require_object(require_array(persisted["routes"], "routes")[0], "route entry")
        # Then: the succeeded entry carries standalone_cpu_build=True and duration export refuses.
        assert summary["kind"] == "run_routes"
        assert entry["status"] == "succeeded"
        assert entry.get(STANDALONE_CPU_BUILD_FIELD) is True
        assert int(str(entry["wall_duration_ns"])) >= 1
        with pytest.raises(BenchmarkError, match="--standalone-cpu-build") as export_error:
            sanitize_run_duration_summary(persisted)
        assert export_error.value.code == "BENCH_PUBLICATION_INELIGIBLE"


def test_should_refuse_absent_rocm_when_observing_preparing_or_diagnosing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an absent ROCm directory with no preflight stubbing and spies after each guard.
    absent_rocm = tmp_path / "absent-rocm"
    absent_rocm.mkdir()
    monkeypatch.setenv("ROCM_PATH", str(absent_rocm))
    lock_path = (tmp_path / "machine.lock").resolve()
    reached_after_preflight: list[str] = []
    monkeypatch.setattr(
        runtime_observation,
        "runtime_outputs",
        lambda *_args, **_kwargs: reached_after_preflight.append("observe"),
    )
    monkeypatch.setattr(
        plan_preparation,
        "source_identity",
        lambda *_args, **_kwargs: reached_after_preflight.append("prepare"),
    )
    # When: observe_session_runtime, prepare_session_plan, and diagnose_forward_plan run directly.
    with pytest.raises(BenchmarkError, match="--standalone-cpu-build") as observe_error:
        runtime_observation.observe_session_runtime(
            _ROOT,
            Path("benchmarks/plans/julia-cpu-forward-session.json"),
            lock_path,
        )
    with (
        closing(FileStore(tmp_path / "prepare-state")) as prepare_store,
        pytest.raises(BenchmarkError, match="--standalone-cpu-build") as prepare_error,
    ):
        plan_preparation.prepare_session_plan(
            _ROOT,
            Path("benchmarks/plans/mojo-cpu-forward-session.json"),
            lock_path,
            prepare_store,
        )
    mojo_execution = _execution_from_plan("mojo-cpu-forward-session")
    cell = BenchmarkCell(
        cell_id="mojo-cpu-diag",
        engine_id="mojo",
        backend_id=str(mojo_execution["backend_id"]),
        profile_id="smoke",
        phase_id=SESSION_BASIS,
        operation="forward",
        requested_execution=mojo_execution,
        estimated_memory_bytes=1,
        timeout_seconds=10,
        iteration_batch_size=1,
        route_binding={"environment": {"ROCM_PATH": str(absent_rocm)}},
    )
    plan = BenchmarkPlan(
        plan_id="mojo-cpu-diag-plan",
        run_mode="development",
        report_kind="correctness",
        decision_digests={},
        cells=(cell,),
        source_path="plan.json",
        source_byte_count=2,
        source_sha256="a" * 64,
        measurement_parameters={
            "measurement_basis": SESSION_BASIS,
            TIME_BUDGET_MEMBER: {},
            "lock_identity": str(lock_path),
        },
    )
    monkeypatch.setattr(diagnostic_plan, "load_plan", lambda *_args: plan)
    monkeypatch.setattr(diagnostic_plan, "preflight_measurement", lambda *_args: None)
    monkeypatch.setattr(
        diagnostic_plan,
        "prepare_measurement_route",
        lambda *_args, **_kwargs: reached_after_preflight.append("diagnose"),
    )
    with (
        closing(FileStore(tmp_path / "diag-state")) as diag_store,
        pytest.raises(BenchmarkError, match="--standalone-cpu-build") as diagnose_error,
    ):
        diagnostic_plan.diagnose_forward_plan(_ROOT, Path("plan.json"), diag_store, 1)
    # Then: all three entrypoints fail closed with BENCH_ENGINE_BUILD before downstream work.
    assert observe_error.value.code == "BENCH_ENGINE_BUILD"
    assert prepare_error.value.code == "BENCH_ENGINE_BUILD"
    assert diagnose_error.value.code == "BENCH_ENGINE_BUILD"
    assert reached_after_preflight == []


def test_should_refuse_uncached_learning_route_without_run_routes_hint_when_rocm_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: registered julia-cpu learning route, absent ROCm, no cached observations, and a spy.
    absent_rocm = tmp_path / "absent-rocm"
    absent_rocm.mkdir()
    monkeypatch.setenv("ROCM_PATH", str(absent_rocm))
    julia_route = select_learning_routes(discover_registered_routes(_ROOT), "julia-cpu")[0]
    reached_probe: list[bool] = []
    monkeypatch.setattr(learning_route_cells, "_candidate_observation_paths", lambda *_args: [])
    monkeypatch.setattr(
        runtime_observation,
        "runtime_outputs",
        lambda *_args, **_kwargs: reached_probe.append(True),
    )
    # When: build_route_binding prepares an uncached learning cell with observe_runtime=True.
    with pytest.raises(BenchmarkError, match="no standalone CPU build mode") as binding_error:
        learning_route_cells.build_route_binding(
            _ROOT,
            tmp_path / "learning-output",
            julia_route,
            learning_route_cells.PlanPreparationOptions(
                route_selector="julia-cpu",
                lock_path=(tmp_path / "machine.lock").resolve(),
                observe_runtime=True,
            ),
        )
    # Then: preflight stops before probing with the learning-specific message, not run-routes.
    assert binding_error.value.code == "BENCH_ENGINE_BUILD"
    assert "run-routes" not in str(binding_error.value)
    assert reached_probe == []


def test_should_align_rocm_preflight_and_cli_help_when_registry_declares_standalone_recipes() -> (
    None
):
    # Given: the registered components in spec/quality-gates.json and the run-routes CLI parser.
    registry = load_json(_ROOT / "spec/quality-gates.json", "quality registry")
    registered_standalone_engines = frozenset(
        str(component["component_id"])
        for value in require_array(registry["components"], "components")
        for component in (require_object(value, "component"),)
        if isinstance(component.get("development"), dict)
        and isinstance(cast(JsonObject, component["development"]).get("standalone_cpu_gates"), dict)
        and bool(
            cast(
                JsonObject,
                cast(JsonObject, component["development"])["standalone_cpu_gates"],
            ).get("build")
        )
    )
    parser = benchmark_cli._create_parser()
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    run_routes_parser = cast(argparse.ArgumentParser, subparsers.choices["run-routes"])
    standalone_action = next(
        action
        for action in run_routes_parser._actions
        if "--standalone-cpu-build" in action.option_strings
    )
    # When: comparing the ROCm preflight engine set and CLI help text against the registry.
    expected_list = ", ".join(sorted(registered_standalone_engines))
    # Then: both match spec/quality-gates.json standalone_cpu_gates.build exactly.
    assert registered_standalone_engines == ROCM_REQUIRED_ENGINES
    assert standalone_action.help is not None
    assert f"({expected_list})" in standalone_action.help
