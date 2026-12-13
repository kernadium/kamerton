"""Shared read-only Git command runner with closed environment and bounded timeout."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import BenchmarkError, parse_json_bytes

HEX_OBJECT_ID_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z", flags=re.ASCII)
SHA1_OBJECT_ID_PATTERN = re.compile(r"[0-9a-f]{40}\Z", flags=re.ASCII)
_GIT_COMMAND_TIMEOUT_SECONDS = 30.0
_MAX_STDERR_CHARS = 240
_STAGED_TOOLS_SCHEMA = "kamerton.coverage-test-tools/v1"
_STAGED_TOOLS_PATH = "build/coverage/tmp/test-tools.json"


class BenchmarkSourceError(ValueError):
    """Raised when benchmark-owned source identity cannot be verified from Git objects."""


@dataclass(frozen=True, slots=True)
class GitRunner:
    """Isolated read-only Git runner for one verified worktree root.

    Security trade-off: command-scope ``safe.directory`` is bound to ``self.worktree``
    for every verified root opened (including a user-supplied ``--results-root``) so
    cross-owner checkouts remain inspectable. Risk is bounded by clearing inherited
    ``GIT_*`` variables, disabling system/global config, network protocols, lazy fetch,
    optional locks, and replace objects, and using only read-only Git inspection commands
    (such as ``rev-parse``, ``cat-file``, ``ls-tree``, and ``show``) without hooks.
    """

    worktree: Path
    executable: Path

    def execute_result(
        self, *arguments: str, stdin_bytes: bytes | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        clean_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        clean_env.update(
            GIT_NO_LAZY_FETCH="1",
            GIT_NO_REPLACE_OBJECTS="1",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0="safe.directory",
            GIT_CONFIG_VALUE_0=str(self.worktree),
            GIT_ALLOW_PROTOCOL="",
        )
        command = (
            str(self.executable),
            "--no-optional-locks",
            "--no-replace-objects",
            "-C",
            str(self.worktree),
            *arguments,
        )
        try:
            return subprocess.run(
                command,
                input=stdin_bytes,
                capture_output=True,
                env=clean_env,
                check=False,
                timeout=_GIT_COMMAND_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise BenchmarkSourceError("Git source query failed to execute") from error

    def execute(self, *arguments: str, stdin_bytes: bytes | None = None) -> bytes:
        completed = self.execute_result(*arguments, stdin_bytes=stdin_bytes)
        if completed.returncode != 0:
            detail = completed.stderr.decode("utf-8", errors="replace").strip()[:_MAX_STDERR_CHARS]
            message = (
                f"Git source query exited non-zero: {detail}"
                if detail
                else "Git source query exited non-zero"
            )
            raise BenchmarkSourceError(message)
        return completed.stdout


def _staged_git_executable(root: Path) -> Path:
    locator = root / _STAGED_TOOLS_PATH
    if locator.is_symlink() or not locator.is_file():
        raise BenchmarkSourceError("Git executable is unavailable and no staged locator exists")
    try:
        document = parse_json_bytes(locator.read_bytes(), "staged test tools")
    except (OSError, BenchmarkError) as error:
        raise BenchmarkSourceError("staged Git locator cannot be parsed") from error
    candidate = document.get("git_executable")
    if document.get("schema") != _STAGED_TOOLS_SCHEMA or not isinstance(candidate, str):
        raise BenchmarkSourceError("staged Git locator schema is invalid")
    return Path(candidate)


def _locate_git_executable(root: Path, git_executable: Path | None) -> Path:
    try:
        if git_executable is None:
            discovered = shutil.which("git")
            selected = (
                Path(discovered).resolve(strict=True)
                if discovered is not None
                else _staged_git_executable(root)
            )
        else:
            selected = git_executable
        resolved = selected.resolve(strict=True)
    except OSError as error:
        raise BenchmarkSourceError("Git executable cannot be resolved") from error
    if (
        not selected.is_absolute()
        or selected.is_symlink()
        or resolved != selected
        or not selected.is_file()
        or not os.access(selected, os.X_OK)
    ):
        raise BenchmarkSourceError("Git executable must be an absolute resolved binary")
    return resolved


def open_git_runner(
    checkout: Path,
    *,
    tool_root: Path | None = None,
    git_executable: Path | None = None,
) -> GitRunner:
    """Open a read-only Git runner after verifying checkout is a Git worktree top level."""
    if not checkout.is_dir():
        raise BenchmarkSourceError("source directory does not exist")
    resolved_checkout = checkout.resolve(strict=True)
    locator_root = resolved_checkout if tool_root is None else tool_root.resolve(strict=True)
    binary = _locate_git_executable(locator_root, git_executable)
    runner = GitRunner(resolved_checkout, binary)
    toplevel = runner.execute("rev-parse", "--show-toplevel").rstrip(b"\n")
    if Path(os.fsdecode(toplevel)).resolve() != resolved_checkout:
        raise BenchmarkSourceError("source directory is not the Git worktree root")
    return runner


def checkout_head_commit(root: Path, *, git_executable: Path | None = None) -> str | None:
    """Return the verified HEAD commit ID for a Git worktree, or None outside Git."""
    try:
        runner = open_git_runner(root, git_executable=git_executable)
        commit = (
            runner.execute("rev-parse", "--verify", "--end-of-options", "HEAD^{commit}")
            .strip()
            .decode("ascii")
        )
    except BenchmarkSourceError, UnicodeDecodeError:
        return None
    return commit if HEX_OBJECT_ID_PATTERN.fullmatch(commit) is not None else None


__all__ = [
    "HEX_OBJECT_ID_PATTERN",
    "SHA1_OBJECT_ID_PATTERN",
    "BenchmarkSourceError",
    "GitRunner",
    "checkout_head_commit",
    "open_git_runner",
]
