"""Registered Rust native build prerequisites decoupled from coverage quality packages."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .. import pinned_cpu, rocm_environment
from ..process_environment import resolved_executable

LLVM_IMAGE_DATA_ROOT = Path("/opt/tracel-llvm-data")
LLVM_IMAGE_CACHE_ROOT = Path("/opt/tracel-llvm-cache")
_NATIVE_ENGINES = frozenset({"rust_cubecl", "rust_burn"})
_STANDALONE_CPU_NATIVE_ENGINES = frozenset({"rust_burn"})


@dataclass(frozen=True, slots=True)
class NativeInputPolicy:
    """Host root locations, ROCm resolver, and error types for Rust native prerequisites."""

    llvm_data_root: Path = LLVM_IMAGE_DATA_ROOT
    llvm_cache_root: Path = LLVM_IMAGE_CACHE_ROOT
    rocm_root_fn: Callable[[Mapping[str, str]], Path] | None = None
    env_error: type[ValueError] = ValueError
    override_error: type[ValueError] = ValueError
    fixed_image: bool = False


DEFAULT_NATIVE_INPUT_POLICY = NativeInputPolicy()


def canonical_strict_directory(
    path: Path, label: str, *, error_type: type[ValueError] = ValueError
) -> Path:
    """Require an existing canonical absolute directory without symlinks."""
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise error_type(f"{label} is absent") from error
    if not path.is_absolute() or path.is_symlink() or resolved != path or not path.is_dir():
        raise error_type(f"{label} is not a canonical directory")
    return resolved


def canonical_input_root(
    name: str,
    expected: Path,
    runner_environment: Mapping[str, str],
    *,
    env_error: type[ValueError] = ValueError,
    override_error: type[ValueError] = ValueError,
) -> Path:
    """Require the caller to supply the exact canonical root directory under ``name``."""
    root = canonical_strict_directory(expected, name, error_type=env_error)
    supplied = [
        (key, value)
        for key, value in runner_environment.items()
        if key.casefold() == name.casefold()
    ]
    if len(supplied) != 1 or supplied[0][0] != name or Path(supplied[0][1]) != root:
        raise override_error(f"caller {name} root differs")
    return root


def registered_engines(
    repository_root: Path, *, env_error: type[ValueError] = ValueError
) -> frozenset[str]:
    """Read registered engine IDs from ``spec/engines.json`` when present."""
    registry = repository_root / "spec/engines.json"
    if not registry.exists() and not registry.is_symlink():
        return frozenset()
    envelope = importlib.import_module("kamerton_smoke.envelope")
    try:
        return frozenset(envelope.load_engine_ids(registry))
    except (OSError, envelope.EngineRegistryError) as error:
        raise env_error("registered engine environment cannot be resolved") from error


def _supplied_value(
    name: str,
    expected: Path,
    runner_environment: Mapping[str, str],
    *,
    override_error: type[ValueError],
) -> None:
    supplied = [
        (key, value)
        for key, value in runner_environment.items()
        if key.casefold() == name.casefold()
    ]
    if supplied and (
        len(supplied) != 1 or supplied[0][0] != name or Path(supplied[0][1]) != expected
    ):
        raise override_error(f"caller {name} differs from the authenticated value")


def reject_native_runtime_configuration(
    repository_root: Path,
    runner_environment: Mapping[str, str],
    *,
    override_error: type[ValueError] = ValueError,
) -> None:
    """Refuse the pinned libraries' ambient environment and upward TOML lookup."""
    names = sorted(
        name for name in runner_environment if name.casefold().startswith(("cubecl_", "burn_"))
    )
    if names:
        raise override_error(f"caller environment contains rejected name {names[0]}")
    directories = set(repository_root.resolve().parents)
    directories.add(repository_root.resolve())
    for relative in ("src/rust", "src/rust/cubecl", "src/rust/burn"):
        directories.add(repository_root / relative)
    for directory in sorted(directories):
        for name in ("cubecl.toml", "CubeCL.toml", "burn.toml", "Burn.toml"):
            candidate = directory / name
            if candidate.exists() or candidate.is_symlink():
                raise override_error(
                    f"ambient native runtime configuration is present: {candidate}"
                )


def _llvm_bundle_inputs(
    runner_environment: Mapping[str, str], policy: NativeInputPolicy
) -> dict[str, str]:
    if not policy.fixed_image:
        return _configured_llvm_inputs(runner_environment, policy)
    data = canonical_input_root(
        "KAMERTON_LLVM_DATA_HOME",
        policy.llvm_data_root,
        runner_environment,
        env_error=policy.env_error,
        override_error=policy.override_error,
    )
    cache = canonical_strict_directory(
        policy.llvm_cache_root, "LLVM image cache root", error_type=policy.env_error
    )
    canonical_strict_directory(
        data / "tracel/tracel-llvm-23.1.0-4", "LLVM retained prefix", error_type=policy.env_error
    )
    values: dict[str, str] = {}
    for name, path in (("XDG_DATA_HOME", data), ("KAMERTON_LLVM_BUNDLE_CACHE", cache)):
        _supplied_value(name, path, runner_environment, override_error=policy.override_error)
        values[name] = path.as_posix()
    return values


def _configured_llvm_inputs(
    environment: Mapping[str, str], policy: NativeInputPolicy
) -> dict[str, str]:
    names = ("KAMERTON_LLVM_DATA_HOME", "KAMERTON_LLVM_BUNDLE_CACHE")
    roots = []
    for name, default in zip(names, (policy.llvm_data_root, policy.llvm_cache_root), strict=True):
        supplied = [(key, value) for key, value in environment.items() if key.upper() == name]
        if supplied and (len(supplied) != 1 or supplied[0][0] != name):
            raise policy.override_error(f"caller {name} must use the exact setting name")
        path = Path(supplied[0][1]) if supplied else default
        roots.append(canonical_strict_directory(path, name, error_type=policy.env_error))
    data, cache = roots
    canonical_strict_directory(
        data / "tracel/tracel-llvm-23.1.0-4", "LLVM retained prefix", error_type=policy.env_error
    )
    _supplied_value("XDG_DATA_HOME", data, environment, override_error=policy.override_error)
    return {"XDG_DATA_HOME": data.as_posix(), names[1]: cache.as_posix()}


def _burn_python_inputs(
    repository_root: Path, runner_environment: Mapping[str, str], policy: NativeInputPolicy
) -> dict[str, str]:
    candidate = repository_root / ".venv/bin/python"
    python = resolved_executable(candidate.as_posix(), "locked canonical Python", policy.env_error)
    if python != Path(sys.executable).resolve(strict=True):
        raise policy.env_error("canonical Python differs from the executing locked host")
    _supplied_value(
        "KAMERTON_CANONICAL_PYTHON",
        candidate,
        runner_environment,
        override_error=policy.override_error,
    )
    return {
        "KAMERTON_CANONICAL_PYTHON": candidate.as_posix(),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OPENBLAS_CORETYPE": pinned_cpu.PINNED_CORE,
        "OPENBLAS_L2_SIZE": pinned_cpu.PINNED_L2_SIZE,
        "OPENBLAS_NUM_THREADS": "1",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4",
    }


def _find_on_path(name: str, path_value: str, *, override_error: type[ValueError]) -> str | None:
    if not path_value:
        return None
    for directory in path_value.split(os.pathsep):
        if not directory or not Path(directory).is_absolute():
            raise override_error(
                f"PATH contains an empty or relative entry before {name}; "
                "use absolute directories so bare tool lookup matches ROCM_PATH"
            )
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.as_posix()
    return None


def _configured_rocm_root(environment: Mapping[str, str], policy: NativeInputPolicy) -> Path:
    rocm = rocm_environment.select_rocm_root(environment, error_type=policy.env_error)
    # The dependency invokes the bare hipconfig name, even with ROCM_PATH set.
    expected = resolved_executable(
        (rocm / "bin/hipconfig").as_posix(), "selected ROCm hipconfig", policy.env_error
    )
    candidate = _find_on_path(
        "hipconfig", environment.get("PATH", ""), override_error=policy.override_error
    )
    if not expected.is_relative_to(rocm) or not candidate:
        raise policy.env_error("PATH must select hipconfig inside ROCM_PATH")
    selected = resolved_executable(candidate, "PATH hipconfig", policy.env_error)
    if selected != expected:
        raise policy.override_error("PATH hipconfig differs from ROCM_PATH")
    return rocm


def validate_rocm_and_llvm_prerequisites(
    runner_environment: Mapping[str, str],
    *,
    policy: NativeInputPolicy = DEFAULT_NATIVE_INPUT_POLICY,
) -> tuple[Path, dict[str, str]]:
    """Read-only check of the exact ROCm/hipconfig and Tracel LLVM roots Rust native builds need."""
    rocm = _configured_rocm_root(runner_environment, policy)
    llvm = _llvm_bundle_inputs(runner_environment, policy)
    return rocm, llvm


def registered_native_inputs(
    repository_root: Path,
    runner_environment: Mapping[str, str],
    *,
    selected_engines: frozenset[str] | None = None,
    standalone_cpu_engines: frozenset[str] = frozenset(),
    policy: NativeInputPolicy = DEFAULT_NATIVE_INPUT_POLICY,
) -> dict[str, str]:
    """Bind only registered native consumers; educational empty-base child stays unchanged."""
    engines = registered_engines(repository_root, env_error=policy.env_error)
    if selected_engines is not None:
        if not selected_engines <= engines:
            raise policy.env_error("selected native engine is outside the registered census")
        engines = selected_engines
    if not standalone_cpu_engines <= _STANDALONE_CPU_NATIVE_ENGINES:
        raise policy.env_error("standalone CPU mode is only declared for rust_burn")
    if policy.fixed_image and standalone_cpu_engines:
        raise policy.env_error("fixed-image coverage forbids standalone CPU native mode")
    values: dict[str, str] = {}
    native_selected = engines & _NATIVE_ENGINES
    if native_selected:
        reject_native_runtime_configuration(
            repository_root, runner_environment, override_error=policy.override_error
        )
        if native_selected - standalone_cpu_engines:
            resolve_rocm = policy.rocm_root_fn or (lambda env: _configured_rocm_root(env, policy))
            values["ROCM_PATH"] = resolve_rocm(runner_environment).as_posix()
            values.update(_llvm_bundle_inputs(runner_environment, policy))
    if "rust_burn" in engines:
        values.update(_burn_python_inputs(repository_root, runner_environment, policy))
    return values
