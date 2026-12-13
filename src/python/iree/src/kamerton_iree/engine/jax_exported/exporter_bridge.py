"""Pure-stdlib subprocess bridge for exporting StableHLO bundles from sibling kamerton_jax."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from .manifest import ExportedScenarioManifest, load_exported_manifest

_JAX_PYTHON_ENV = "KAMERTON_JAX_PYTHON"
_TOOL_RECORD_NAMES: tuple[str, ...] = (
    "kamerton-shared-tool.json",
    ".kamerton-tool-record.json",
)
_JAX_LOCK_KEY = "requirements/python_jax-rocm-runtime.lock.txt"
_EXPORT_TIMEOUT_SECONDS = 180


def _expected_jax_lock_sha256(source_root: Path) -> str | None:
    lock_path = source_root / _JAX_LOCK_KEY
    if lock_path.is_symlink() or not lock_path.is_file():
        return None
    try:
        return hashlib.sha256(lock_path.read_bytes()).hexdigest()
    except OSError:
        return None


def _read_runtime_record(directory: Path) -> Mapping[str, object] | None:
    for record_name in _TOOL_RECORD_NAMES:
        record_path = directory / record_name
        if record_path.is_symlink() or not record_path.is_file():
            continue
        try:
            loaded = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(loaded, Mapping):
            return loaded
    return None


def _is_jax_runtime_directory(directory: Path, expected_lock_sha256: str) -> bool:
    record = _read_runtime_record(directory)
    if record is None:
        return False
    lock_inputs = record.get("lock_inputs")
    return (
        record.get("kind") == "python-runtime"
        and isinstance(lock_inputs, Mapping)
        and lock_inputs.get(_JAX_LOCK_KEY) == expected_lock_sha256
        and (directory / "bin/python").is_file()
    )


def resolve_jax_python(source_root: Path) -> Path:
    """Locate the lockfile-verified sibling python_jax interpreter without importing JAX."""

    expected_lock_sha256 = _expected_jax_lock_sha256(source_root)
    if expected_lock_sha256 is None:
        raise RuntimeError(f"pinned python_jax lockfile is missing under {source_root}")
    override = os.environ.get(_JAX_PYTHON_ENV)
    if override:
        candidate = Path(override)
        if not candidate.is_file():
            raise RuntimeError(f"{_JAX_PYTHON_ENV} points to a missing interpreter: {candidate}")
        candidate_abs = candidate.absolute()
        if candidate_abs.parent.name != "bin" or candidate_abs.name != "python":
            raise RuntimeError(
                f"{_JAX_PYTHON_ENV} must point to a runtime bin/python executable: {candidate}"
            )
        if not _is_jax_runtime_directory(candidate_abs.parent.parent, expected_lock_sha256):
            raise RuntimeError(
                f"{_JAX_PYTHON_ENV} runtime failed lockfile verification: {candidate}"
            )
        return candidate_abs
    staged_dir = source_root / "build/quality/python_jax/runtime"
    if _is_jax_runtime_directory(staged_dir, expected_lock_sha256):
        return staged_dir / "bin/python"
    sibling_store = Path(sys.prefix).resolve().parent
    if sibling_store.is_dir():
        for candidate_dir in sorted(sibling_store.iterdir()):
            if _is_jax_runtime_directory(candidate_dir, expected_lock_sha256):
                return candidate_dir / "bin/python"
    raise RuntimeError(
        "pinned python_jax interpreter is absent; set "
        f"{_JAX_PYTHON_ENV} or bootstrap build/quality/python_jax/runtime"
    )


def export_configuration_stablehlo_bundle(
    source_root: Path,
    configuration_bytes: bytes,
    output_directory: Path,
    *,
    include_optimizer: bool = True,
    prediction_only: bool = False,
) -> ExportedScenarioManifest:
    """Export one canonical configuration to StableHLO via sibling kamerton_jax CLI."""

    if prediction_only and include_optimizer:
        raise ValueError("prediction-only StableHLO export requires include_optimizer=False")
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration_path = output_directory / "configuration.json"
    configuration_path.write_bytes(configuration_bytes)

    jax_python = resolve_jax_python(source_root)
    pythonpath_entries = (
        str(source_root / "src/python/jax/src"),
        str(source_root / "src/python/shared/src"),
        str(source_root / "canonical-reference/src"),
    )
    child_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join(pythonpath_entries),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "JAX_PLATFORMS": "cpu",
        "JAX_ENABLE_X64": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "GPU_DEVICE_ORDINAL": "",
    }
    command = [
        str(jax_python),
        "-B",
        "-m",
        "kamerton_jax.runner.stablehlo_export",
        "--configuration",
        str(configuration_path),
        "--output-dir",
        str(output_directory),
    ]
    if not include_optimizer:
        command.append("--graph-only")
    if prediction_only:
        command.append("--prediction-only")
    completed = subprocess.run(
        command,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=_EXPORT_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"python_jax StableHLO export failed (rc={completed.returncode}): "
            f"{completed.stderr.strip()}"
        )
    return load_exported_manifest(output_directory)


__all__ = [
    "export_configuration_stablehlo_bundle",
    "resolve_jax_python",
]
