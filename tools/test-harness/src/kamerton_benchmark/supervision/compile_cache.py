"""Per-start isolated compiler cache creation and pre-launch verification.

Every fresh engine start receives its own empty, owner-only compiler cache directories so
starts never reuse compiled kernels from an earlier start or from ambient host caches.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import cast

from ..jsonio import BenchmarkError, JsonObject, JsonValue

ISOLATED_COMPILE_CACHE_VARIABLES: tuple[str, ...] = (
    "TRITON_CACHE_DIR",
    "JAX_COMPILATION_CACHE_DIR",
    "MIOPEN_USER_DB_PATH",
    "MIOPEN_CUSTOM_CACHE_DIR",
    "AMD_COMGR_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "XDG_CACHE_HOME",
)
_SUBDIRECTORY_NAMES: dict[str, str] = {
    "TRITON_CACHE_DIR": "triton",
    "JAX_COMPILATION_CACHE_DIR": "jax",
    "MIOPEN_USER_DB_PATH": "miopen-db",
    "MIOPEN_CUSTOM_CACHE_DIR": "miopen-cache",
    "AMD_COMGR_CACHE_DIR": "comgr",
    "TORCHINDUCTOR_CACHE_DIR": "torch-inductor",
    "XDG_CACHE_HOME": "xdg-cache",
}
_PERSISTENT_XLA_CACHE_PATTERN = re.compile(
    r"(?:^|\s)--xla_(?:gpu|cpu)_persistent_cache_dir(?:=|\s|$)"
)
_OWNER_ONLY_MASK = 0o777
_OWNER_ONLY_DIR_MODE = 0o700
_SESSION_PREFIX_CHARS = 12
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9._-]+\Z", re.ASCII)


def _refuse_persistent_xla_cache_flags(environment: Mapping[str, str]) -> None:
    xla_flags = environment.get("XLA_FLAGS", "")
    if _PERSISTENT_XLA_CACHE_PATTERN.search(xla_flags) is not None:
        raise BenchmarkError(
            "BENCH_COMPILE_CACHE",
            "XLA_FLAGS must not configure a persistent compile cache directory",
        )


def _require_owner_only_directory(path: Path, *, label: str) -> Path:
    if not path.is_absolute() or ".." in path.parts:
        raise BenchmarkError(
            "BENCH_COMPILE_CACHE", f"{label} must be a clean absolute directory path"
        )
    try:
        metadata = os.lstat(path)
    except OSError as error:
        raise BenchmarkError("BENCH_COMPILE_CACHE", f"{label} is not accessible") from error
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        raise BenchmarkError("BENCH_COMPILE_CACHE", f"{label} must be a real non-symlink directory")
    if metadata.st_uid != os.getuid():
        raise BenchmarkError("BENCH_COMPILE_CACHE", f"{label} must be owned by the current user")
    if stat.S_IMODE(metadata.st_mode) & _OWNER_ONLY_MASK != _OWNER_ONLY_DIR_MODE:
        raise BenchmarkError("BENCH_COMPILE_CACHE", f"{label} must have 0700 permissions")
    return path.resolve(strict=True)


def _require_empty_directory(path: Path, *, label: str) -> None:
    try:
        with os.scandir(path) as entries:
            if next(entries, None) is not None:
                raise BenchmarkError(
                    "BENCH_COMPILE_CACHE",
                    f"{label} must be empty at start launch so no compiled artifact is reused",
                )
    except OSError as error:
        raise BenchmarkError("BENCH_COMPILE_CACHE", f"{label} could not be scanned") from error


def verify_isolated_compile_cache(
    environment: Mapping[str, str], *, expected_root: Path
) -> JsonObject:
    """Verify every compiler cache variable names a distinct empty owner-only dir inside root."""
    _refuse_persistent_xla_cache_flags(environment)
    resolved_root = _require_owner_only_directory(expected_root, label="compile cache root")
    seen_paths: set[Path] = set()
    for variable in ISOLATED_COMPILE_CACHE_VARIABLES:
        raw_value = environment.get(variable)
        if not raw_value:
            raise BenchmarkError(
                "BENCH_COMPILE_CACHE",
                f"{variable} must be set to an isolated empty directory at launch",
            )
        candidate = Path(raw_value)
        resolved = _require_owner_only_directory(candidate, label=variable)
        if resolved.parent != resolved_root:
            raise BenchmarkError(
                "BENCH_COMPILE_CACHE",
                f"{variable} must reside directly inside the start's isolated compile cache root",
            )
        if resolved in seen_paths:
            raise BenchmarkError(
                "BENCH_COMPILE_CACHE",
                f"{variable} shares a directory with another compile cache variable",
            )
        _require_empty_directory(resolved, label=variable)
        seen_paths.add(resolved)
    return {
        "isolated": True,
        "verified_at_launch": True,
        "variables": cast(list[JsonValue], list(ISOLATED_COMPILE_CACHE_VARIABLES)),
    }


def prepare_isolated_compile_cache(
    session_id: str, environment: Mapping[str, str], cleanup: ExitStack
) -> tuple[dict[str, str], JsonObject]:
    """Create and verify a fresh per-start compiler cache environment, cleaned up on exit."""
    _refuse_persistent_xla_cache_flags(environment)
    token = session_id[:_SESSION_PREFIX_CHARS]
    if not token or _SAFE_TOKEN.fullmatch(token) is None:
        raise BenchmarkError("BENCH_COMPILE_CACHE", "session identifier is invalid for cache root")
    cache_root = Path(tempfile.mkdtemp(prefix=f"kamerton-compile-cache-{token}-"))
    cleanup.callback(shutil.rmtree, cache_root, ignore_errors=True)
    cache_root.chmod(_OWNER_ONLY_DIR_MODE)
    isolated_environment = dict(environment)
    for variable in ISOLATED_COMPILE_CACHE_VARIABLES:
        subdir = cache_root / _SUBDIRECTORY_NAMES[variable]
        subdir.mkdir(mode=_OWNER_ONLY_DIR_MODE)
        subdir.chmod(_OWNER_ONLY_DIR_MODE)
        isolated_environment[variable] = str(subdir)
    verification = verify_isolated_compile_cache(isolated_environment, expected_root=cache_root)
    return isolated_environment, verification


__all__ = [
    "ISOLATED_COMPILE_CACHE_VARIABLES",
    "prepare_isolated_compile_cache",
    "verify_isolated_compile_cache",
]
