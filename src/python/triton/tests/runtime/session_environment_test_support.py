"""The environment every python_triton test session starts from, prepared before collection.

Triton cache: a python_triton session never runs on a warm Triton cache, because a warm cache
hides compile-time warnings that ``-W error`` turns into compile errors when a kernel compiles.
``TRITON_CACHE_DIR`` must be absent or name an empty directory. When it is absent the session
creates a private empty directory under the temporary directory, exports its absolute path to every
child process, and removes it when the session ends; a given directory is made absolute and must be
empty, otherwise the session stops before collecting a test.

Tuning store: a session replays only the dense product kernel's default tile unless the caller
names a tuning store, so no result depends on choices another run tuned. When
KAMERTON_TUNING_STORE is absent the session exports a private empty store and removes it when it
ends; a given store is kept as given.

Git (the closed coverage environment): Triton's producer identity runs ``git`` by name, and the
coverage runner starts the suite with an empty PATH. When ``git`` is not on PATH, the session
resolves it the way the canonical tests do, through the runner's receipt
``build/coverage/tmp/test-tools.json`` (schema ``kamerton.coverage-test-tools/v1``), and puts a
private directory holding only a ``git`` link to that exact executable first on PATH, so the
environment stays closed to every other tool. A malformed receipt stops the session; without git
and without a receipt nothing changes, and the tests that need git fail as they would.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from kamerton_smoke.process import StagedExecutableError, staged_executable

TRITON_CACHE_VARIABLE: Final = "TRITON_CACHE_DIR"
TUNING_STORE_VARIABLE: Final = "KAMERTON_TUNING_STORE"
REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[5]
TEST_TOOLS_RECEIPT: Final = "build/coverage/tmp/test-tools.json"
TEST_TOOLS_SCHEMA: Final = "kamerton.coverage-test-tools/v1"


@dataclass(frozen=True, slots=True)
class SessionEnvironment:
    """What the session prepared: its Triton cache, whether it owns it, its git directory and
    the tuning store it created, if any."""

    triton_cache: Path
    owns_triton_cache: bool
    git_directory: Path | None = None
    tuning_store: Path | None = None

    def release(self) -> None:
        """Remove what the session created; a caller's directory is left as the run left it."""

        if self.owns_triton_cache:
            shutil.rmtree(self.triton_cache, ignore_errors=True)
        if self.git_directory is not None:
            shutil.rmtree(self.git_directory, ignore_errors=True)
        if self.tuning_store is not None:
            shutil.rmtree(self.tuning_store, ignore_errors=True)


def prepare_triton_cache(environment: MutableMapping[str, str]) -> tuple[Path, bool]:
    """Export an empty absolute Triton cache; return it and whether the session created it."""

    given = environment.get(TRITON_CACHE_VARIABLE)
    if given is None or not given:
        created = Path(tempfile.mkdtemp(prefix="kamerton-python_triton-triton-cache-"))
        environment[TRITON_CACHE_VARIABLE] = str(created)
        return created, True
    cache = Path(given).absolute()
    if cache.exists() and (not cache.is_dir() or any(cache.iterdir())):
        raise pytest.UsageError(
            f"{TRITON_CACHE_VARIABLE}={cache} is not an empty directory; an Triton session starts "
            "from an empty Triton cache so no result depends on a cache another run warmed "
            f"(unset {TRITON_CACHE_VARIABLE} or point it at an empty directory)"
        )
    environment[TRITON_CACHE_VARIABLE] = str(cache)
    return cache, False


def prepare_tuning_store(environment: MutableMapping[str, str]) -> Path | None:
    """Export a private empty tuning store unless one is given; return the one created."""

    if environment.get(TUNING_STORE_VARIABLE):
        return None
    created = Path(tempfile.mkdtemp(prefix="kamerton-python_triton-tuning-store-"))
    environment[TUNING_STORE_VARIABLE] = str(created)
    return created


def receipt_git_executable(receipt: Path) -> Path:
    """Return the exact git executable the coverage runner recorded, or stop the session."""

    try:
        return staged_executable(receipt.parents[3], "git")
    except StagedExecutableError as error:
        raise pytest.UsageError(f"coverage test-tools receipt {receipt}: {error}") from error


def prepare_git(environment: MutableMapping[str, str], repository_root: Path) -> Path | None:
    """Put only the receipt's git first on PATH when PATH has none; return that directory."""

    search_path = environment.get("PATH", os.defpath)
    if shutil.which("git", path=search_path) is not None:
        return None
    receipt = repository_root / TEST_TOOLS_RECEIPT
    if not receipt.exists() and not receipt.is_symlink():
        return None
    if receipt.is_symlink() or not receipt.is_file():
        raise pytest.UsageError(f"coverage test-tools receipt {receipt} is not a regular file")
    executable = receipt_git_executable(receipt)
    directory = Path(tempfile.mkdtemp(prefix="kamerton-python_triton-git-"))
    (directory / "git").symlink_to(executable)
    environment["PATH"] = os.pathsep.join(
        entry for entry in (str(directory), environment.get("PATH", "")) if entry
    )
    return directory


def prepare_session_environment(
    environment: MutableMapping[str, str], repository_root: Path = REPOSITORY_ROOT
) -> SessionEnvironment:
    """Prepare every session precondition in the given (process) environment."""

    cache, owned = prepare_triton_cache(environment)
    try:
        git_directory = prepare_git(environment, repository_root)
    except pytest.UsageError:
        SessionEnvironment(cache, owned).release()
        raise
    return SessionEnvironment(cache, owned, git_directory, prepare_tuning_store(environment))


def session_environment() -> MutableMapping[str, str]:
    """The live process environment the session prepares (children inherit it)."""

    return os.environ


__all__ = [
    "REPOSITORY_ROOT",
    "TEST_TOOLS_RECEIPT",
    "TEST_TOOLS_SCHEMA",
    "TRITON_CACHE_VARIABLE",
    "TUNING_STORE_VARIABLE",
    "SessionEnvironment",
    "prepare_git",
    "prepare_session_environment",
    "prepare_triton_cache",
    "prepare_tuning_store",
    "receipt_git_executable",
    "session_environment",
]
