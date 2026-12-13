"""Exact compiler-file custody and ROCm metadata lookup shared by the Python family.

Numerical source, compiler options, execution and predicate meaning remain
backend-owned. This is a kernels concern: compiler-file custody and selected
ROCm deployment metadata, not runner orchestration. The 128-file/64-MiB limits
are raw-evidence resource ceilings, not compiler-target facts, contract limits
or new numerical tolerances.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

_FILE_LIMIT = 128
_TOTAL_BYTE_LIMIT = 64 * 1024 * 1024
_ROCM_FILE_ROLES = frozenset((".info/version",))


def selected_rocm_root() -> Path:
    """Select one existing deployment lazily; a bad explicit root never falls back."""
    supplied = [name for name in os.environ if name.casefold() == "rocm_path"]
    if supplied and supplied != ["ROCM_PATH"]:
        raise RuntimeError("ROCm deployment override must use only uppercase ROCM_PATH")
    value = os.environ.get("ROCM_PATH", "/opt/rocm")
    if not value or any(character in value for character in "\0\r\n;"):
        raise RuntimeError("ROCM_PATH must name a nonempty absolute deployment directory")
    path = Path(value)
    if not path.is_absolute():
        raise RuntimeError("ROCM_PATH must name an absolute deployment directory")
    try:
        root = path.resolve(strict=True)
        if not root.is_dir():
            raise RuntimeError("selected ROCm deployment is not a directory")
    except OSError as error:
        raise RuntimeError("selected ROCm deployment directory is absent") from error
    return root


def selected_rocm_file(root: Path, relative_path: str) -> Path:
    """Resolve only an owned metadata role, contained in the already selected root."""
    if relative_path not in _ROCM_FILE_ROLES:
        raise ValueError("unknown selected ROCm file role")
    candidate = root / relative_path
    try:
        resolved = candidate.resolve(strict=True)
        if (
            root.resolve(strict=True) != root
            or not root.is_dir()
            or not resolved.is_relative_to(root)
            or candidate.is_symlink()
            or not resolved.is_file()
        ):
            raise RuntimeError("selected ROCm file is not a contained regular file")
    except OSError as error:
        raise RuntimeError("selected ROCm file is absent") from error
    return resolved


@dataclass(frozen=True, slots=True)
class EmittedCapabilityFile:
    """One raw compiler-emitted file, named relative to this invocation's private stage."""

    name: str
    payload: bytes

    @property
    def sha256(self) -> str:
        """Bind exact emitted bytes rather than a filename or assumed instruction class."""
        return hashlib.sha256(self.payload).hexdigest()


def capture_emitted_files(
    stage: Path, initial_material_byte_count: int
) -> tuple[EmittedCapabilityFile, ...]:
    """Snapshot complete regular outputs only inside this invocation's private stage."""
    files: list[EmittedCapabilityFile] = []
    total = initial_material_byte_count
    if total <= 0 or total > _TOTAL_BYTE_LIMIT:
        raise RuntimeError("capability compiler module exceeds its capture byte bound")
    for path in sorted(stage.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("capability compiler emitted a symbolic link")
        if path.is_dir():
            continue
        if not path.is_file() or len(files) >= _FILE_LIMIT:
            raise RuntimeError("capability compiler emitted foreign or excessive files")
        size = path.stat().st_size
        if size <= 0 or total + size > _TOTAL_BYTE_LIMIT:
            raise RuntimeError("capability compiler emitted an empty or excessive file")
        payload = path.read_bytes()
        if len(payload) != size:
            raise RuntimeError("capability compiler output changed before capture")
        files.append(EmittedCapabilityFile(path.relative_to(stage).as_posix(), payload))
        total += size
    if not files:
        raise RuntimeError("capability compiler retained no emitted files")
    return tuple(files)
