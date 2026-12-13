"""The two registered Python SDK children reuse the shared Python coverage adapter."""

from __future__ import annotations

import hashlib
import importlib
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from kamerton_build.gpu_authority import HIDDEN_DEVICES

from .. import bootstrap

SDK_CHILDREN = {
    "python_jax_coverage_child": (
        "python_jax",
        "jax",
        "requirements/python_jax-rocm-runtime.lock.txt",
    ),
    "python_iree_coverage_child": (
        "python_iree",
        "iree",
        "requirements/python_iree-runtime.lock.txt",
    ),
}
SDK_COMMAND_IDS = frozenset(
    f"{engine}_coverage_run" for engine, _package, _lock in SDK_CHILDREN.values()
)
# The registered runtime host of each SDK child, which its ordinary test row also names.
RUNTIME_CHILDREN = {
    f"build/quality/{engine}/runtime/bin/python": environment_id
    for environment_id, (engine, _package, _lock) in SDK_CHILDREN.items()
}
_ISOLATION = (
    "fresh private scratch folder per run under authenticated TMPDIR, the same for the ordinary "
    "and the covered run: TMPDIR is its tmp, HOME and XDG_CACHE_HOME its home, and pytest "
    "receives --basetemp and --junitxml inside it"
)
_SHA256_LENGTH = 64
_HOST_DEVICE_VALUES: Mapping[str, str] = {
    **HIDDEN_DEVICES,
    "GPU_DEVICE_ORDINAL": "",
}
_EXACT_VALUES: Mapping[str, str] = {
    "JAX_PLATFORMS": "cpu",
    "JAX_ENABLE_X64": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def _import_roots(package: str) -> str:
    return (
        f"src/python/{package}/src:src/python/{package}/tests:src/python/shared/src:"
        "canonical-reference/src:canonical-reference:tools/quality/src:"
        f"tools/test-harness/src:tools/test-harness/tests:src/python/{package}"
    )


def is_rocm_device_environment(environment: Mapping[str, str]) -> bool:
    """Whether an ordinary JAX command selects ROCm with every device mask unset."""
    return environment.get("JAX_PLATFORMS") == "rocm" and all(
        name not in environment for name in _HOST_DEVICE_VALUES
    )


def _exact_values(engine: str, *, allow_rocm_device: bool = False) -> Mapping[str, str]:
    if engine == "python_jax" and allow_rocm_device:
        return {
            **_EXACT_VALUES,
            "JAX_PLATFORMS": "rocm",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
    return {
        **_EXACT_VALUES,
        **(_HOST_DEVICE_VALUES if engine == "python_jax" else {}),
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }


def child_policy(environment_id: str) -> Mapping[str, object]:
    """IREE includes native execution; JAX retains its host-only device policy."""
    engine, package, lock = SDK_CHILDREN[environment_id]
    return {
        "base_environment_id": "closed_child",
        "runtime_path": f"build/quality/{engine}/runtime/bin/python",
        "lock_paths": ["requirements/quality.lock.txt", lock],
        "authentication": (
            "the project's CPython minor version, with the patch recorded, "
            "and complete merged installed lock inventory"
        ),
        "PATH": f"build/quality/{engine}/runtime/bin",
        "isolation": _ISOLATION,
        "PYTHONPATH": _import_roots(package),
        "exact_values": dict(_exact_values(engine)),
        "input_binding": "selected SDK executable bytes and both lock file bytes",
        "measurement": "merged Python coverage database, adapter and declared floors",
    }


def require_child_policy(environment: Mapping[str, object], environment_id: str) -> None:
    if environment.get(environment_id) != child_policy(environment_id):
        gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
        raise gate.CoverageError("COV001_INVALID_INPUT", "Python SDK child environment differs")


def child_environment(
    root: Path,
    environment_id: str,
    closed: Mapping[str, str],
    *,
    allow_rocm_device: bool = False,
) -> Mapping[str, str]:
    """Use authenticated SDK roots, with device visibility for IREE and ordinary ROCm JAX runs.

    The result is the same on every call, so the ordinary and the covered run can be compared;
    isolated_run adds each run's own scratch folder at launch.
    """
    engine, package, _lock = SDK_CHILDREN[environment_id]
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
    try:
        python = bootstrap.require_engine_runtime(root, engine)
    except (OSError, RuntimeError) as error:
        raise gate.CoverageError("COV001_INVALID_INPUT", str(error)) from error
    unmasked = engine == "python_iree" or (engine == "python_jax" and allow_rocm_device)
    return {
        **{
            name: value
            for name, value in closed.items()
            if not unmasked or name not in _HOST_DEVICE_VALUES
        },
        "PATH": python.parent.as_posix(),
        "PYTHONPATH": _import_roots(package),
        **_exact_values(engine, allow_rocm_device=allow_rocm_device),
    }


def child_for_command(command_id: object) -> str | None:
    """The SDK child environment a coverage command runs in, if it is an SDK command."""
    for environment_id, (engine, _package, _lock) in SDK_CHILDREN.items():
        if command_id == f"{engine}_coverage_run":
            return environment_id
    return None


def isolated_run(
    environment_id: str, environment: Mapping[str, str], argv: Sequence[str]
) -> tuple[Mapping[str, str], tuple[str, ...]]:
    """One run's private scratch folder: its own tmp, home, cache, pytest basetemp and JUnit file.

    The ordinary and the covered run both launch through this, so they isolate alike.
    """
    engine = SDK_CHILDREN[environment_id][0]
    scratch = Path(tempfile.mkdtemp(prefix=f"{engine}-run-", dir=environment["TMPDIR"]))
    (scratch / "tmp").mkdir()
    (scratch / "home").mkdir()
    isolated = {
        **environment,
        "TMPDIR": (scratch / "tmp").as_posix(),
        "HOME": (scratch / "home").as_posix(),
        "XDG_CACHE_HOME": (scratch / "home").as_posix(),
    }
    suffix = (f"--basetemp={scratch / 'pytest'}", f"--junitxml={scratch / 'junit.xml'}")
    return isolated, (*argv, *suffix)


def launch_child(
    root: Path, environment_id: str, argv: Sequence[str], closed: Mapping[str, str]
) -> tuple[Mapping[str, str], tuple[str, ...]]:
    """The SDK child and argv a registered JAX or IREE coverage command launches with."""
    if tuple(argv[:1]) != (child_policy(environment_id)["runtime_path"],):
        gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
        raise gate.CoverageError("COV001_INVALID_INPUT", "Python SDK command host differs")
    return isolated_run(environment_id, child_environment(root, environment_id, closed), argv)


def _records(root: Path, paths: Sequence[Path]) -> dict[str, object]:
    records: dict[str, object] = {}
    for path in paths:
        content = path.read_bytes()
        records[path.relative_to(root).as_posix()] = {
            "byte_count": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    return records


def input_fields(
    root: Path,
    engine_ids: Sequence[str],
) -> Mapping[str, object]:
    """Bind the actual installed SDKs; historical evidence cannot supply a missing runtime."""
    selected: dict[str, object] = {}
    gate = importlib.import_module("kamerton_quality.coverage_core.coverage_gate")
    engines = {engine for engine, _package, _lock in SDK_CHILDREN.values() if engine in engine_ids}
    if not engines:
        return {}
    for engine, _package, lock in SDK_CHILDREN.values():
        if engine not in engines:
            continue
        try:
            python = bootstrap.require_engine_runtime(root, engine)
            paths = (python, root / "requirements/quality.lock.txt", root / lock)
            selected[engine] = _records(root, paths)
        except (OSError, RuntimeError) as error:
            raise gate.CoverageError("COV001_INVALID_INPUT", str(error)) from error
    return {"python_sdk_runtime_inputs": selected}
