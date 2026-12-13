"""Stdlib-only fixture host discovery usable from both quality and MAX Python."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from kamerton_build.process_environment import resolve_executable_host
from kamerton_build.rocm_environment import DEFAULT_ROCM_ROOT
from kamerton_smoke.process import staged_executable

_REPOSITORY = Path(__file__).resolve().parents[4]


def fixture_rocm_env() -> dict[str, str] | None:
    """Default ROCM_PATH for read-only Make queries under a closed PATH."""
    if not os.environ.get("ROCM_PATH") and DEFAULT_ROCM_ROOT.is_dir():
        return {**os.environ, "ROCM_PATH": str(DEFAULT_ROCM_ROOT)}
    return None


def fixture_executable(name: str = "git", *, repository_root: Path | None = None) -> Path:
    """Use ordinary discovery or the staged real host's installed tool directory."""
    discovered = shutil.which(name)
    if discovered is not None:
        return Path(discovered).resolve(strict=True)
    git_host = staged_executable(repository_root or _REPOSITORY, "git")
    if name == "git":
        return git_host
    # Discovery only: these installed peers are not exported on any child PATH.
    return resolve_executable_host(name, {"PATH": str(git_host.parent)})
