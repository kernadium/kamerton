"""Launch a committed XLA graphics route under a harness tuning store, as a run does."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.runtime_routes import runtime_route
from kamerton_benchmark.jsonio import JsonObject, require_object
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.publication.same_computation import (
    PHASE_VARIABLE,
    ROOTS_PATH,
    STORE_VARIABLE,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_ARGV = ("/usr/local/bin/kamerton-engine", "serve")
_DECLARED = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
_CHOICE = "xla_gpu_per_fusion_autotune_cache_dir/33016cdd49cda069/fusion.pb"
ROOT_OF = {"python_jax": "jax-autotune", "julia": "reactant-autotune"}


def _execution(route_name: str) -> JsonObject:
    """The committed route's requested execution, exactly as its plans carry it."""
    path = _REPOSITORY_ROOT / f"benchmarks/plans/{route_name}-forward-session.json"
    settings = json.loads(path.read_bytes())
    return require_object(settings["requested_execution"], "requested execution")


def launch_repository(tmp_path: Path) -> Path:
    """The repository root a launch declares its tuning roots in."""
    return tmp_path / "repository"


def _repository(tmp_path: Path) -> Path:
    root = launch_repository(tmp_path)
    (root / ROOTS_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / ROOTS_PATH).write_bytes((_REPOSITORY_ROOT / ROOTS_PATH).read_bytes())
    return root


def launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route_name: str,
    phase: str | None,
    *,
    measured: bool,
) -> tuple[JsonObject, dict[str, str], JsonObject]:
    """Launch the committed route with the harness store and phase; return its binding parts."""
    monkeypatch.setenv(STORE_VARIABLE, str(tmp_path / "store"))
    if phase is None:
        monkeypatch.delenv(PHASE_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(PHASE_VARIABLE, phase)
    execution = _execution(route_name)
    route = runtime_route(_REPOSITORY_ROOT, execution)
    cell = BenchmarkCell(
        cell_id=route_name,
        engine_id=str(execution["engine_id"]),
        backend_id=str(execution["backend_id"]),
        profile_id="synthetic",
        phase_id="ordinary",
        operation="forward",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=1,
        iteration_batch_size=1,
    )
    child_launch = measurement_routes.ChildLaunch(dict(_DECLARED), _ARGV, route, measured=measured)
    child, fields = measurement_routes._launch_same_computation(
        _repository(tmp_path), cell, child_launch, tmp_path / "logs"
    )
    binding: JsonObject = {
        "environment": dict(_DECLARED),
        "argv": list(_ARGV),
        "requested_execution": execution,
        "route": route,
        **fields,
    }
    return binding, child, fields


def tune(tmp_path: Path, binding: JsonObject) -> None:
    """What the engine writes while tuning: its context record and one per-fusion choice."""
    engine = str(require_object(binding["requested_execution"], "execution")["engine_id"])
    namespace = tmp_path / "store" / ROOT_OF[engine] / "context-identity"
    (namespace / _CHOICE).parent.mkdir(parents=True)
    (namespace / "context.json").write_bytes(b'{"device":"gfx1151"}')
    (namespace / _CHOICE).write_bytes(b"tuned tile")
