"""Pre-clock and pre-probe ROCm SDK preflight checks for standalone CPU build admission."""

from __future__ import annotations

import json
import tempfile
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.runtime_observation import ObservationOptions
from kamerton_benchmark.forward_session.runtime_routes import runtime_route
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.learning import cli as learning_cli
from kamerton_benchmark.measurement import measurement_execution
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner.runner import RouteRunOptions, run_routes
from kamerton_benchmark.route_runner.summary import SUMMARY_FILENAME
from kamerton_benchmark.runtime.standalone_cpu_build import (
    STANDALONE_CPU_BUILD_FIELD,
    effective_standalone_cpu_build,
    require_rocm_preflight,
)
from kamerton_benchmark.storage.store import FileStore

_ROOT = Path(__file__).resolve().parents[4]


def _stage_rocm_tree(root: Path) -> Path:
    rocm = root / "fake-rocm"
    for relative, executable in (
        ("include/hip/hip_runtime_api.h", False),
        ("lib/llvm/bin/clang++", True),
        ("lib/llvm/bin/clang-tidy", True),
        ("include/hsa/hsa.h", False),
        ("include/hsa/hsa_ext_amd.h", False),
        ("lib/llvm/bin/llvm-objdump", True),
        ("bin/hipconfig", True),
    ):
        target = rocm / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("#!/bin/sh\n" if executable else "/* stub */\n", encoding="utf-8")
        if executable:
            target.chmod(0o755)
    return rocm


def _execution_from_plan(plan_name: str) -> JsonObject:
    document = json.loads((_ROOT / "benchmarks/plans" / f"{plan_name}.json").read_bytes())
    return cast(JsonObject, document["requested_execution"])


def test_should_enforce_rocm_preflight_when_rocm_sdk_is_absent_or_partial(
    tmp_path: Path,
) -> None:
    # Given: empty, partial-Julia (header only, no clang++/clang-tidy), and complete ROCm trees.
    empty_rocm = tmp_path / "no-rocm"
    empty_rocm.mkdir()
    full_rocm = _stage_rocm_tree(tmp_path)
    partial_julia = tmp_path / "partial-julia-rocm"
    header = partial_julia / "include/hip/hip_runtime_api.h"
    header.parent.mkdir(parents=True)
    header.write_text("/* header only */\n", encoding="utf-8")
    no_rocm_env = {"ROCM_PATH": str(empty_rocm)}
    has_rocm_env = {"ROCM_PATH": str(full_rocm)}
    cpu_plans = (
        ("rust_burn", "rust-burn-cpu-forward-session", False),
        ("mojo", "mojo-cpu-forward-session", False),
        ("julia", "julia-cpu-forward-session", True),
        ("julia", "julia-reactant-cpu-forward-session", True),
    )
    # When: checking standalone CPU admission and ROCm preflight across CPU plans.
    for engine_id, plan_name, needs_route in cpu_plans:
        execution = _execution_from_plan(plan_name)
        route = runtime_route(_ROOT, execution) if needs_route else None
        # Then: absent ROCm or partial Julia SDK refuses before build; complete SDK passes.
        assert (
            effective_standalone_cpu_build(_ROOT, engine_id, execution, requested=True, route=route)
            is True
        )
        assert (
            effective_standalone_cpu_build(
                _ROOT, engine_id, execution, requested=False, route=route
            )
            is False
        )
        with pytest.raises(
            BenchmarkError, match="kamerton bench run-routes --standalone-cpu-build"
        ) as preflight_error:
            require_rocm_preflight(
                _ROOT, engine_id, execution, route=route, environment=no_rocm_env
            )
        assert preflight_error.value.code == "BENCH_ENGINE_BUILD"
        if engine_id == "julia":
            with pytest.raises(BenchmarkError, match="clang\\+\\+") as partial_error:
                require_rocm_preflight(
                    _ROOT,
                    engine_id,
                    execution,
                    route=route,
                    environment={"ROCM_PATH": str(partial_julia)},
                )
            assert partial_error.value.code == "BENCH_ENGINE_BUILD"
        require_rocm_preflight(_ROOT, engine_id, execution, route=route, environment=has_rocm_env)


def test_should_refuse_absent_rocm_before_clock_starts_when_queued_plan_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a queued ordinary Mojo CPU plan with ROCm absent and a PointWallObserver spy.
    empty_rocm = tmp_path / "no-rocm"
    empty_rocm.mkdir()
    mojo_execution = _execution_from_plan("mojo-cpu-forward-session")
    cell = BenchmarkCell(
        cell_id="mojo-cpu",
        engine_id="mojo",
        backend_id=str(mojo_execution["backend_id"]),
        profile_id="smoke",
        phase_id=SESSION_BASIS,
        operation="forward",
        requested_execution=mojo_execution,
        estimated_memory_bytes=1,
        timeout_seconds=10,
        iteration_batch_size=1,
        route_binding={"environment": {"ROCM_PATH": str(empty_rocm)}},
    )
    plan = BenchmarkPlan(
        plan_id="mojo-cpu",
        run_mode="development",
        report_kind="benchmark",
        decision_digests={},
        cells=(cell,),
        source_path="plan.json",
        source_byte_count=2,
        source_sha256="a" * 64,
        measurement_parameters={},
    )
    clock_started: list[bool] = []
    monkeypatch.setattr(
        measurement_execution,
        "PointWallObserver",
        lambda **_kwargs: clock_started.append(True),
    )
    # When: run_measurement_cell executes the queued plan.
    with (
        closing(FileStore(tmp_path / "clock-state")) as store,
        pytest.raises(BenchmarkError, match="--standalone-cpu-build") as preclock_error,
    ):
        measurement_execution.run_measurement_cell(
            _ROOT,
            store,
            measurement_execution.CellWork(plan=plan, cell=cell),
            {"job_id": "job-1"},
            measurement_execution.CellAttempt(attempt_id="att-1", lock={"inode": 1}),
        )
    # Then: ROCm preflight fails with the switch hint before PointWallObserver is constructed.
    assert preclock_error.value.code == "BENCH_ENGINE_BUILD"
    assert clock_started == []


def test_should_refuse_absent_rocm_before_lock_when_learning_check_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a learning check cell for mojo CPU with ROCm absent and a build spy.
    no_rocm = tmp_path / "no-rocm"
    no_rocm.mkdir()
    execution = _execution_from_plan("mojo-cpu-forward-session")
    cell = BenchmarkCell(
        cell_id="mojo-train",
        engine_id="mojo",
        backend_id=str(execution["backend_id"]),
        profile_id="learning",
        phase_id=SESSION_BASIS,
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=10,
        iteration_batch_size=1,
        route_binding={"environment": {"ROCM_PATH": str(no_rocm)}},
    )
    plan = BenchmarkPlan(
        plan_id="mojo-train-plan",
        run_mode="development",
        report_kind="correctness",
        decision_digests={},
        cells=(cell,),
        source_path="plan.json",
        source_byte_count=2,
        source_sha256="a" * 64,
        measurement_parameters={},
    )
    built: list[bool] = []
    monkeypatch.setattr(learning_cli, "load_plan", lambda *_args: plan)
    monkeypatch.setattr(
        learning_cli, "prepare_measurement_route", lambda *_args, **_kwargs: built.append(True)
    )
    # When: learning check executes against the ROCm-absent Mojo CPU plan.
    with (
        closing(FileStore(tmp_path / "learning-state")) as store,
        pytest.raises(BenchmarkError, match="no standalone CPU build mode") as error,
    ):
        learning_cli._execute_check(
            _ROOT,
            store,
            learning_cli._ExecutionTarget(
                plan_path=Path("plan.json"),
                cell_id="mojo-train",
                task_path=Path("task.json"),
                run_id="run-1",
                lock_path=(tmp_path / "machine.lock").resolve(),
            ),
        )
    # Then: ROCm preflight fails closed before locking or building without run-routes hint.
    assert error.value.code == "BENCH_ENGINE_BUILD"
    assert "run-routes" not in str(error.value)
    assert built == []


def test_should_preflight_rocm_and_mark_summary_when_run_routes_targets_julia_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a ROCm-absent environment and a stubbed runtime observer recording mode calls.
    no_rocm = tmp_path / "no-rocm"
    no_rocm.mkdir()
    monkeypatch.setenv("ROCM_PATH", str(no_rocm))
    observed_modes: list[bool] = []

    def fake_observe(
        _root: Path,
        settings_path: Path,
        _lock: Path,
        *,
        options: ObservationOptions | None = None,
    ) -> JsonObject:
        del settings_path
        observed_modes.append(False if options is None else options.standalone_cpu_build)
        return {"runtime_observation": {"path": "obs/julia-cpu.json"}}

    def stop_prepare(*_args: object, **_kwargs: object) -> JsonObject:
        raise BenchmarkError("BENCH_TEST_STOP", "stop after runtime probe")

    monkeypatch.setattr(route_runner, "observe_session_runtime", fake_observe)
    monkeypatch.setattr(route_runner, "prepare_session_plan", stop_prepare)
    lock_path = (tmp_path / "machine.lock").resolve()
    bench_root = _ROOT / "build/benchmark"
    bench_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bench_root, prefix="standalone-preflight-") as owned:
        owned_parent = Path(owned)
        ordinary_root = owned_parent / "ordinary"
        standalone_root = owned_parent / "standalone"
        # When: run-routes executes julia-cpu ordinarily and with --standalone-cpu-build.
        with (
            closing(FileStore(ordinary_root)) as ordinary_store,
            pytest.raises(BenchmarkError) as ordinary_error,
        ):
            run_routes(
                _ROOT,
                ordinary_store,
                RouteRunOptions(
                    lock_path=lock_path,
                    routes=("julia-cpu",),
                    deferred_retries=False,
                ),
            )
        ordinary_summary = load_json(ordinary_root / SUMMARY_FILENAME, "ordinary summary")
        ordinary_entry = require_object(
            require_array(ordinary_summary["routes"], "routes")[0], "entry"
        )
        modes_after_ordinary = list(observed_modes)
        with (
            closing(FileStore(standalone_root)) as standalone_store,
            pytest.raises(BenchmarkError),
        ):
            run_routes(
                _ROOT,
                standalone_store,
                RouteRunOptions(
                    lock_path=lock_path,
                    routes=("julia-cpu",),
                    deferred_retries=False,
                    standalone_cpu_build=True,
                ),
            )
        captured = capsys.readouterr()
        standalone_summary = load_json(standalone_root / SUMMARY_FILENAME, "standalone summary")
        standalone_entry = require_object(
            require_array(standalone_summary["routes"], "routes")[0], "entry"
        )
        # Then: ordinary fails pre-probe; standalone warns, probes, and marks routes-summary.
        assert ordinary_error.value.code == "BENCH_RUN_ROUTES_FAILED"
        assert modes_after_ordinary == []
        assert ordinary_entry["error_code"] == "BENCH_ENGINE_BUILD"
        assert "kamerton bench run-routes --standalone-cpu-build" in str(
            ordinary_entry["error_message"]
        )
        assert STANDALONE_CPU_BUILD_FIELD not in ordinary_entry
        assert "NOT PUBLISHABLE: route julia-cpu runs with --standalone-cpu-build" in captured.err
        assert observed_modes == [True]
        assert standalone_entry.get(STANDALONE_CPU_BUILD_FIELD) is True
        assert standalone_entry["error_code"] == "BENCH_TEST_STOP"


def test_should_preserve_existing_summary_when_run_routes_refuses_populated_state_dir(
    tmp_path: Path,
) -> None:
    # Given: a uniquely owned temporary directory containing an existing routes-summary.json.
    bench_root = _ROOT / "build/benchmark"
    bench_root.mkdir(parents=True, exist_ok=True)
    sentinel_bytes = b'{"existing":"preserve"}\n'
    with tempfile.TemporaryDirectory(dir=bench_root, prefix="standalone-existing-") as owned:
        state_dir = Path(owned) / "existing"
        state_dir.mkdir()
        sentinel_path = state_dir / SUMMARY_FILENAME
        sentinel_path.write_bytes(sentinel_bytes)
        # When: run_routes targets the populated state directory.
        with (
            closing(FileStore(state_dir)) as store,
            pytest.raises(BenchmarkError) as refusal,
        ):
            run_routes(
                _ROOT,
                store,
                RouteRunOptions(
                    lock_path=(tmp_path / "machine.lock").resolve(),
                    routes=("julia-cpu",),
                    deferred_retries=False,
                    standalone_cpu_build=True,
                ),
            )
        # Then: run_routes refuses with BENCH_FILE_EXISTS and leaves existing output untouched.
        assert refusal.value.code == "BENCH_FILE_EXISTS"
        assert sentinel_path.read_bytes() == sentinel_bytes
