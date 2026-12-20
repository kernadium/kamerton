"""Explicit --standalone-cpu-build admission, read-only ROCm preflight, and path isolation."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    require_string,
)
from ..machine.measurement_fitness import physical_target

STANDALONE_CPU_BUILD_FIELD = "standalone_cpu_build"
MOJO_STANDALONE_CPU_OUTPUT = Path("build/mojo/cpu-only/kamerton-engine-mojo")

_ROCM_REQUIRED_FILES_BY_ENGINE: dict[str, tuple[tuple[str, bool], ...]] = {
    "julia": (
        ("include/hip/hip_runtime_api.h", False),
        ("lib/llvm/bin/clang++", True),
        ("lib/llvm/bin/clang-tidy", True),
    ),
    "mojo": (
        ("include/hsa/hsa.h", False),
        ("include/hsa/hsa_ext_amd.h", False),
        ("lib/llvm/bin/llvm-objdump", True),
    ),
    "rust_burn": (("bin/hipconfig", True),),
}
ROCM_REQUIRED_ENGINES = frozenset(_ROCM_REQUIRED_FILES_BY_ENGINE)


def has_standalone_cpu_build(root: Path, engine_id: str) -> bool:
    """True only when spec/quality-gates.json declares standalone_cpu_gates.build for engine_id."""
    registry = load_json(root / "spec/quality-gates.json", "actual quality registry")
    rows = [
        require_object(value, "component")
        for value in require_array(registry.get("components"), "components")
    ]
    selected = [row for row in rows if row.get("component_id") == engine_id]
    if len(selected) != 1:
        return False
    development = selected[0].get("development")
    if not isinstance(development, dict):
        return False
    standalone = development.get("standalone_cpu_gates")
    if not isinstance(standalone, dict):
        return False
    commands = standalone.get("build")
    return isinstance(commands, list) and bool(commands)


def effective_standalone_cpu_build(
    root: Path,
    engine_id: str,
    execution: JsonObject,
    *,
    requested: bool,
    route: JsonObject | None = None,
) -> bool:
    """Apply explicit --standalone-cpu-build only to CPU routes declaring a standalone recipe."""
    if not requested:
        return False
    if physical_target(execution, route) != "cpu":
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            "--standalone-cpu-build is only valid for CPU routes",
        )
    if has_standalone_cpu_build(root, engine_id):
        return True
    raise BenchmarkError(
        "BENCH_ARGUMENTS",
        f"{engine_id} has no standalone CPU build recipe; omit --standalone-cpu-build",
    )


def standalone_cpu_flag(document: JsonObject) -> bool:
    """Parse optional standalone_cpu_build field strictly: absent or literal True only."""
    if STANDALONE_CPU_BUILD_FIELD not in document:
        return False
    value = document[STANDALONE_CPU_BUILD_FIELD]
    if value is not True:
        raise BenchmarkError(
            "BENCH_ROUTE_INPUT",
            "standalone_cpu_build must be omitted or literal true",
        )
    return True


def verify_standalone_cpu_flag_allowed(
    root: Path,
    engine_id: str,
    execution: JsonObject,
    document: JsonObject,
    *,
    route: JsonObject | None = None,
) -> bool:
    """Validate optional standalone_cpu_build against the selected CPU route and registry."""
    enabled = standalone_cpu_flag(document)
    if not enabled:
        return False
    if physical_target(execution, route) != "cpu" or not has_standalone_cpu_build(root, engine_id):
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD",
            f"standalone_cpu_build is not allowed for {engine_id} on this route",
        )
    return True


def _missing_rocm_sdk_details(engine_id: str, environment: Mapping[str, str]) -> list[str]:
    required = _ROCM_REQUIRED_FILES_BY_ENGINE.get(engine_id, ())
    if not required:
        return []
    rocm_environment = importlib.import_module("kamerton_build.rocm_environment")
    try:
        rocm_root: Path = rocm_environment.select_rocm_root(environment)
    except ValueError as error:
        return [str(error)]
    missing: list[str] = []
    for relative, executable in required:
        target = rocm_root / relative
        if not target.is_file() or (executable and not os.access(target, os.X_OK)):
            missing.append(f"{target} is absent")
    return missing


@dataclass(frozen=True, slots=True)
class _RocmPreflightRequest:
    root: Path
    engine_id: str
    execution: JsonObject
    route: JsonObject | None = None


def _run_rocm_preflight(
    request: _RocmPreflightRequest,
    environment: Mapping[str, str] | None,
    *,
    standalone_supported: bool,
) -> None:
    if request.engine_id not in _ROCM_REQUIRED_FILES_BY_ENGINE:
        return
    if physical_target(request.execution, request.route) != "cpu" or not has_standalone_cpu_build(
        request.root, request.engine_id
    ):
        return
    missing = _missing_rocm_sdk_details(
        request.engine_id, os.environ if environment is None else environment
    )
    if missing:
        remediation = (
            "install ROCm or run `kamerton bench run-routes --standalone-cpu-build` for a "
            "non-publishable standalone CPU build"
            if standalone_supported
            else "install ROCm; learning checks have no standalone CPU build mode"
        )
        raise BenchmarkError(
            "BENCH_ENGINE_BUILD",
            f"{request.engine_id} ordinary build requires ROCm ({'; '.join(missing)}); "
            f"{remediation}",
        )


def require_rocm_preflight(
    root: Path,
    engine_id: str,
    execution: JsonObject,
    *,
    route: JsonObject | None = None,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Stop before building if a CPU point needs ROCm and --standalone-cpu-build was omitted.

    Outside the point measurement clock (PointWallObserver) and strictly read-only: performs only
    stat/access checks on ROCm SDK files with zero device opens, subprocess launches, environment
    edits, or file writes. Route, preparation, and scheduler elapsed-time clocks still include
    preflight cost unmodified.
    """
    _run_rocm_preflight(
        _RocmPreflightRequest(root=root, engine_id=engine_id, execution=execution, route=route),
        environment,
        standalone_supported=True,
    )


def require_rocm_preflight_without_standalone(
    root: Path,
    engine_id: str,
    execution: JsonObject,
    *,
    route: JsonObject | None = None,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Read-only ROCm preflight for operations (such as learning) without a standalone CPU mode."""
    _run_rocm_preflight(
        _RocmPreflightRequest(root=root, engine_id=engine_id, execution=execution, route=route),
        environment,
        standalone_supported=False,
    )


def refuse_samefile_or_symlink_alias(candidate: Path, forbidden: Path, label: str) -> None:
    """Refuse symlinks or hardlink/samefile aliases between standalone CPU and mixed outputs."""
    if candidate.is_symlink() or candidate.resolve(strict=True) != candidate.absolute():
        raise BenchmarkError("BENCH_ENGINE_BUILD", f"{label} traverses a symlink")
    if forbidden.exists():
        try:
            same = candidate.samefile(forbidden)
        except OSError:
            same = False
        if same:
            raise BenchmarkError(
                "BENCH_ENGINE_BUILD",
                f"{label} aliases the mixed shipping output {forbidden.name}",
            )


def validate_standalone_cpu_selection(
    root: Path, engine_ids: tuple[str, ...], *, has_gpu: bool
) -> None:
    """Validate --standalone-cpu-build against a route-runner selection."""
    if has_gpu:
        raise BenchmarkError(
            "BENCH_ARGUMENTS", "--standalone-cpu-build cannot be combined with GPU routes"
        )
    unsupported = sorted(
        {engine_id for engine_id in engine_ids if not has_standalone_cpu_build(root, engine_id)}
    )
    if unsupported:
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            "--standalone-cpu-build is only valid for routes with a standalone CPU build recipe "
            f"(unsupported: {', '.join(unsupported)})",
        )


def verify_standalone_cpu_outputs(
    engine_id: str, build_outputs: list[JsonValue], *, standalone_cpu: bool
) -> None:
    """Enforce output-path separation between standalone CPU and mixed builds on replay."""
    if engine_id == "mojo":
        expected = MOJO_STANDALONE_CPU_OUTPUT.as_posix()
        for value in build_outputs:
            output_path = require_string(require_object(value, "output")["path"], "output path")
            if standalone_cpu and output_path != expected:
                raise BenchmarkError(
                    "BENCH_ENGINE_EXECUTABLE", "standalone CPU Mojo build must use cpu-only output"
                )
            if not standalone_cpu and output_path == expected:
                raise BenchmarkError(
                    "BENCH_ENGINE_EXECUTABLE", "ordinary Mojo build cannot use cpu-only output"
                )
    elif engine_id == "rust_burn":
        for value in build_outputs:
            output_path = require_string(require_object(value, "output")["path"], "output path")
            if standalone_cpu and not output_path.startswith("build/rust-burn-cpu/"):
                raise BenchmarkError(
                    "BENCH_ENGINE_EXECUTABLE",
                    "standalone CPU rust_burn build must use build/rust-burn-cpu/",
                )
            if not standalone_cpu and output_path.startswith("build/rust-burn-cpu/"):
                raise BenchmarkError(
                    "BENCH_ENGINE_EXECUTABLE",
                    "ordinary rust_burn build cannot use build/rust-burn-cpu/",
                )


__all__ = [
    "MOJO_STANDALONE_CPU_OUTPUT",
    "ROCM_REQUIRED_ENGINES",
    "STANDALONE_CPU_BUILD_FIELD",
    "effective_standalone_cpu_build",
    "has_standalone_cpu_build",
    "refuse_samefile_or_symlink_alias",
    "require_rocm_preflight",
    "require_rocm_preflight_without_standalone",
    "standalone_cpu_flag",
    "validate_standalone_cpu_selection",
    "verify_standalone_cpu_flag_allowed",
    "verify_standalone_cpu_outputs",
]
