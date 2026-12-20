"""Shipping runtime launch prefixes and environments, without importing or launching engines."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import cast

from kamerton_smoke.python_layout import PythonLayoutError, validate_python_comparison_anchors

from ..comparison.identity import PYTORCH_ENGINE_ID
from ..jsonio import BenchmarkError, JsonObject, load_json, read_regular_file, require_object
from ..measurement.measurement_routes import _layout_row, _route_identity
from ..models import BenchmarkCell
from ..runtime.interpreted_runtime import has_interpreted_admission
from ..runtime.registered_runtime import RegisteredLauncher, has_registered_runtime
from ..runtime.routes import admitted_julia_route
from ..storage.artifacts import file_record

# Routes whose bundled ROCm LLVM libomp scans and rewrites the main-thread CPU affinity mask
# during OPEN or RUN(1) unless KMP_AFFINITY=disabled is set.
_LIBOMP_AFFINITY_DISABLED_ROUTES = frozenset(
    {
        (PYTORCH_ENGINE_ID, "cpu"),
        (PYTORCH_ENGINE_ID, "rocm"),
        ("python_triton", "gpu"),
    }
)


_DEVICE_VISIBILITY_VARIABLES = (
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
)


def _hide_cpu_devices(child: dict[str, str]) -> None:
    child.update(dict.fromkeys(_DEVICE_VISIBILITY_VARIABLES, ""))


def uses_runtime(engine: str) -> bool:
    return has_registered_runtime(engine) or has_interpreted_admission(engine)


def runtime_route(root: Path, execution: JsonObject) -> JsonObject:
    """Use the ordinary layout join, including Julia's native wire/physical-device distinction."""
    cell = BenchmarkCell(
        cell_id="runtime-route",
        engine_id=str(execution["engine_id"]),
        backend_id=str(execution["backend_id"]),
        profile_id="runtime-route",
        operation="forward",
        phase_id="ordinary",
        requested_execution=execution,
        estimated_memory_bytes=1,
        timeout_seconds=1,
        iteration_batch_size=1,
    )
    row, _layout = _layout_row(root, cell)
    return _route_identity(row, cell)


def runtime_outputs(
    root: Path, engine: str
) -> tuple[list[str], list[JsonObject], list[JsonObject]]:
    """Bind the named Julia wrapper or the selected locked Python host, never a substitute."""
    if has_registered_runtime(engine):
        launcher = RegisteredLauncher.read(root, engine)
        path = root / launcher.artifact
        if not path.is_file():
            raise BenchmarkError("BENCH_ENGINE_BUILD", "build the registered Julia wrapper first")
        if read_regular_file(path) != read_regular_file(root / launcher.template):
            raise BenchmarkError(
                "BENCH_RUNTIME_IDENTITY", "Julia wrapper differs from its template"
            )
        return [str(path)], [file_record(root, path)], [file_record(root, root / launcher.template)]
    python, locks = _python_host(root, "python_triton" if engine == PYTORCH_ENGINE_ID else engine)
    # The ordinary interpreted-binding reader authenticates this exact registered module suffix.
    layout = load_json(root / "spec/python-package-layout.json", "Python layout")
    if engine == PYTORCH_ENGINE_ID:
        try:
            anchors = validate_python_comparison_anchors(layout)
        except PythonLayoutError as error:
            raise BenchmarkError("BENCH_ENGINE_LAYOUT", str(error)) from error
        for anchor in anchors:
            if anchor.anchor_id == engine and anchor.import_package == "kamerton_pytorch":
                return [str(python), "-m", anchor.import_package], [], locks
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "eager PyTorch comparison package is absent")
    rows = cast(list[JsonObject], layout["engines"])
    selected = [row for row in rows if row["engine_id"] == engine]
    if len(selected) != 1:
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "Python engine layout is ambiguous")
    executable = require_object(selected[0]["executable"], "Python entry point")
    entry = str(executable["entry_point"]).partition(":")[0]
    if not entry.endswith(".__main__"):
        raise BenchmarkError("BENCH_ENGINE_LAYOUT", "Python module entry point differs")
    return [str(python), "-m", entry.removesuffix(".__main__")], [], locks


def _python_host(root: Path, engine: str) -> tuple[Path, list[JsonObject]]:
    """Read existing shared-install metadata; require_engine_runtime would launch probes."""
    bootstrap = import_module("kamerton_quality.bootstrap")
    shared = import_module("kamerton_build.shared_tools")
    try:
        versions = bootstrap.locked_versions(root / shared.QUALITY_LOCK)
        composition = bootstrap._engine_composition(root, engine, versions)
        directory = shared.locate(
            root,
            f"build/quality/{engine}/runtime",
            "python-runtime",
            composition.inputs(root),
        )
        python = directory / "bin/python"
        if not python.is_file():
            raise RuntimeError("selected SDK interpreter is absent")
    except (KeyError, RuntimeError, OSError) as error:
        raise BenchmarkError(
            "BENCH_RUNTIME_UNAVAILABLE",
            f"{engine} needs its registered, authenticated dedicated SDK; no .venv fallback",
        ) from error
    return python, [file_record(root, root / name) for name in composition.locks]


def runtime_environment(root: Path, execution: JsonObject, base: dict[str, str]) -> dict[str, str]:
    """Record the ordinary route's required import/depot and allocator settings explicitly."""
    engine = str(execution["engine_id"])
    child = dict(base)
    child["OPENBLAS_NUM_THREADS"] = "1"
    child["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    child["XLA_REACTANT_GPU_PREALLOCATE"] = "false"
    if has_registered_runtime(engine):
        shared = import_module("kamerton_build.shared_tools")
        registered = admitted_julia_route(engine, execution)
        route = "cpu" if registered.runs_on_host_cpu else "rocm"
        try:
            child["JULIA_DEPOT_PATH"] = shared.julia_depot_path(root, reactant_route=route)
        except (RuntimeError, OSError) as error:
            raise BenchmarkError(
                "BENCH_RUNTIME_UNAVAILABLE", "Julia needs its authenticated existing shared depot"
            ) from error
        child["JULIA_LOAD_PATH"] = "@:@stdlib"
        if registered.runs_on_host_cpu and any(
            name in child for name in _DEVICE_VISIBILITY_VARIABLES
        ):
            _hide_cpu_devices(child)
        return child
    package = engine.removeprefix("python_")
    child["PYTHONPATH"] = ":".join(
        (
            str(root / f"src/python/{package}/src"),
            str(root / "canonical-reference/src"),
            str(root / "src/python/shared/src"),
            child["PYTHONPATH"],
        )
    )
    if engine == "python_jax":
        child["JAX_ENABLE_X64"] = "1"
        child["JAX_PLATFORMS"] = "cpu" if execution["device_id"] == "cpu" else "rocm"
    if (engine, execution.get("target_id")) in _LIBOMP_AFFINITY_DISABLED_ROUTES:
        child["KMP_AFFINITY"] = "disabled"
    if execution["device_id"] == "cpu":
        _hide_cpu_devices(child)
    return child
