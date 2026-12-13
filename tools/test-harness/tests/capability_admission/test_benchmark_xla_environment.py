"""Closed child-environment controls; synthetic boundaries never execute XLA or a GPU."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest
from benchmark_source_support import synthetic_source_identity
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.measurement import measurement_inputs, measurement_routes
from kamerton_benchmark.measurement.measurement_routes import require_xla_preallocation_disabled
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.runtime import runtime_identity

PREALLOCATION_DISABLED = {
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    "XLA_REACTANT_GPU_PREALLOCATE": "false",
}
ENVIRONMENT_DIAGNOSTIC = (
    "XLA GPU measurement requires XLA_PYTHON_CLIENT_PREALLOCATE=false "
    "and XLA_REACTANT_GPU_PREALLOCATE=false in its explicit closed environment"
)
BOUNDARY_DIAGNOSTIC = "synthetic post-environment boundary reached"


def xla_execution(engine: str) -> tuple[JsonObject, JsonObject]:
    """Build only the declared identities consumed by the real route guard."""
    execution: JsonObject = {
        "engine_id": engine,
        "backend_id": "reactant_xla" if engine == "julia" else "rocm",
        "provider_id": "synthetic-xla",
        "device_id": "synthetic-device",
        "target_id": "native" if engine == "julia" else "gpu",
    }
    route: JsonObject = {
        **execution,
        "target_id": "gpu",
        "target_identity_scheme": "hip_gcn_arch_name",
        "status": "implemented",
    }
    return execution, route


def guarded_boundary(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    engine: str,
    entry: str,
    environment: dict[str, str],
) -> tuple[Callable[[], object], Mock]:
    """Stop the actual caller at its first post-guard dependency, before any engine work."""
    execution, route = xla_execution(engine)
    source = synthetic_source_identity(root, engine_id=engine)
    binding: JsonObject = {
        **source,
        "engine_id": engine,
        "repository_root": str(root),
        "requested_execution": execution,
        "environment": dict(environment),
        "route": route,
        "layout": {"path": "synthetic-layout.json", "sha256": "0" * 64},
        "engine_registry_sha256": "0" * 64,
        "quality_registry_sha256": "0" * 64,
    }
    declaration: JsonObject = {
        "argv": ["/synthetic/not-executed"],
        "environment": dict(environment),
        "runtime_inputs": [],
        "build_outputs": [],
        "producer_identity_sha256": "0" * 64,
        "qualification": None,
        "gpu_device_path": "/sys/synthetic-not-observed",
    }
    cell = BenchmarkCell(
        cell_id="xla-environment-control",
        engine_id=engine,
        backend_id=str(execution["backend_id"]),
        profile_id="synthetic",
        phase_id="ordinary",
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=1,
        iteration_batch_size=1,
        route_binding=declaration,
    )
    monkeypatch.setattr(runtime_identity, "source_identity", synthetic_source_identity)
    boundary = Mock(side_effect=RuntimeError(BOUNDARY_DIAGNOSTIC))
    if entry == "prepare":
        monkeypatch.setattr(
            measurement_routes,
            "load_engine_rows",
            lambda *_args, **_kwargs: [{"engine_id": engine}],
        )
        monkeypatch.setattr(measurement_routes, "_layout_row", lambda *_args: ({}, {}))
        monkeypatch.setattr(measurement_routes, "_route_identity", lambda *_args: route)
        monkeypatch.setattr(measurement_routes, "runtime_input_closure", boundary)
        return (
            lambda: measurement_routes.prepare_measurement_route(
                root, cell, root / "logs", measured=True
            ),
            boundary,
        )
    if entry == "reverify":
        monkeypatch.setattr(measurement_routes, "verify_output_staging", boundary)
        return (
            lambda: measurement_routes.reverify_measurement_route(
                root, binding, log_directory=root / "logs"
            ),
            boundary,
        )
    # Exact source authentication is now the first dependency AFTER the environment guard.
    monkeypatch.setattr(measurement_inputs, "verify_source_binding", boundary)
    return lambda: measurement_inputs.verify_route_inputs(
        root, binding, cell, measured=True
    ), boundary


@pytest.mark.parametrize(
    "engine", [pytest.param("python_jax", id="jax"), pytest.param("julia", id="reactant")]
)
@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("prepare", id="before-runtime-probe-build"),
        pytest.param("reverify", id="before-runtime-recheck"),
        pytest.param("replay", id="retained-binding-replay"),
    ],
)
@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(("XLA_PYTHON_CLIENT_PREALLOCATE", None), id="python-missing"),
        pytest.param(("XLA_PYTHON_CLIENT_PREALLOCATE", "true"), id="python-enabled"),
        pytest.param(("XLA_PYTHON_CLIENT_PREALLOCATE", "False"), id="python-not-exact"),
        pytest.param(("XLA_REACTANT_GPU_PREALLOCATE", None), id="reactant-missing"),
        pytest.param(("XLA_REACTANT_GPU_PREALLOCATE", "true"), id="reactant-enabled"),
        pytest.param(("XLA_REACTANT_GPU_PREALLOCATE", "0"), id="reactant-not-exact"),
    ],
)
def test_should_refuse_xla_gpu_environment_when_either_recorded_limit_is_not_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    entry: str,
    fault: tuple[str, str | None],
) -> None:
    # Given: safe parent values cannot repair an unsafe or absent closed-child value.
    name, value = fault
    for variable in PREALLOCATION_DISABLED:
        monkeypatch.setenv(variable, "false")
    environment = dict(PREALLOCATION_DISABLED)
    if value is None:
        environment.pop(name)
    else:
        environment[name] = value
    invoke, boundary = guarded_boundary(monkeypatch, tmp_path, engine, entry, environment)
    # When: the actual preparation, recheck or replay caller validates the declared child.
    with pytest.raises(BenchmarkError) as failure:
        invoke()
    # Then: the exact safety guard fires before its next dependency can do work.
    assert failure.value.code == "BENCH_ROUTE_ENVIRONMENT"
    assert str(failure.value) == ENVIRONMENT_DIAGNOSTIC
    boundary.assert_not_called()


@pytest.mark.parametrize(
    "engine", [pytest.param("python_jax", id="jax"), pytest.param("julia", id="reactant")]
)
@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("prepare", id="before-runtime-probe-build"),
        pytest.param("reverify", id="before-runtime-recheck"),
        pytest.param("replay", id="retained-binding-replay"),
    ],
)
def test_should_reach_next_dependency_when_both_closed_xla_limits_are_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str, entry: str
) -> None:
    # Given: the declared environment is safe even when parent defaults would enable allocation.
    for name in PREALLOCATION_DISABLED:
        monkeypatch.setenv(name, "true")
    environment = dict(PREALLOCATION_DISABLED)
    invoke, boundary = guarded_boundary(monkeypatch, tmp_path, engine, entry, environment)
    # When: the same actual caller passes its environment guard.
    with pytest.raises(RuntimeError) as reached:
        invoke()
    # Then: its first synthetic dependency is reached without mutating declared values.
    assert str(reached.value) == BOUNDARY_DIAGNOSTIC
    boundary.assert_called_once()
    assert environment == PREALLOCATION_DISABLED


@pytest.mark.parametrize(
    "engine,target",
    [
        pytest.param("python_jax", "cpu", id="jax-cpu"),
        pytest.param("julia", "cpu", id="reactant-cpu"),
        pytest.param("python_triton", "gpu", id="non-xla-gpu"),
    ],
)
def test_should_leave_other_environments_unchanged_when_route_does_not_use_xla_gpu(
    engine: str, target: str
) -> None:
    # Given: an unrelated route has no XLA environment declarations.
    environment: dict[str, str] = {}
    execution: JsonObject = {"engine_id": engine, "target_id": target}
    # When: the same narrowly scoped requirement checks it.
    require_xla_preallocation_disabled(execution, environment)
    # Then: no inferred GPU capability or unrelated environment policy is introduced.
    assert environment == {}


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("requested_execution", id="missing-execution"),
        pytest.param("route", id="missing-route"),
    ],
)
def test_should_refuse_live_binding_when_its_execution_or_route_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    # Given: actual revalidation requires both authenticated fields, even for a non-XLA route.
    source = synthetic_source_identity(tmp_path, engine_id="python_jax")
    execution, route = xla_execution("python_jax")
    binding: JsonObject = {
        **source,
        "engine_id": "python_jax",
        "requested_execution": execution,
        "route": route,
        "environment": dict(PREALLOCATION_DISABLED),
    }
    del binding[field]
    monkeypatch.setattr(runtime_identity, "source_identity", synthetic_source_identity)
    boundary = Mock(side_effect=RuntimeError(BOUNDARY_DIAGNOSTIC))
    monkeypatch.setattr(measurement_routes, "verify_output_staging", boundary)
    # When: live revalidation checks its required binding before runtime staging/probing.
    with pytest.raises(BenchmarkError, match="must be an object") as caught:
        measurement_routes.reverify_measurement_route(
            tmp_path, binding, log_directory=tmp_path / "logs"
        )
    # Then: absence is a coded admission failure, not a KeyError or an environment fallback.
    assert caught.value.code == "BENCH_SCHEMA_TYPE"
    boundary.assert_not_called()
