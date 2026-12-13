"""Authenticate the exact committed source bytes used by an artifact generator."""

from __future__ import annotations

import os
import re
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, TypedDict, final

from kamerton_smoke.process import StagedExecutableError, selected_executable
from kamerton_smoke.source_inputs import (
    SourceInputError,
    input_tree_file,
    project_consumed_versions,
    python_project_inputs,
    untracked_input_candidates,
    verified_input_tree,
)

_REVISION: Final = re.compile(r"[0-9a-f]{40}\Z", flags=re.ASCII)
_SOURCE_PATH: Final = re.compile(r"[A-Za-z0-9._/-]+\Z", flags=re.ASCII)


class GenerationSourceError(RuntimeError):
    """Report an invalid, unavailable, or uncommitted generation source."""


class GenerationSourceRecord(TypedDict):
    """Actual producing checkout facts for ordinary numerical witness reports."""

    source_commit: str
    source_dirty: bool


@final
@dataclass(frozen=True, slots=True)
class CommittedGenerationSource:
    """Carry one measured commit identity and the exact matching input bytes read once."""

    reference_revision: str
    payloads: tuple[tuple[str, bytes], ...]
    source_tree: str


def validate_generation_source_paths(source_paths: tuple[str, ...]) -> None:
    """Require one explicit, canonical, bytewise-ordered source closure."""

    if type(source_paths) is not tuple or any(type(value) is not str for value in source_paths):
        raise GenerationSourceError("generator source paths must be a tuple of strings")
    expected = tuple(sorted(set(source_paths), key=lambda value: value.encode("utf-8")))
    if not source_paths or source_paths != expected:
        raise GenerationSourceError("generator source paths must be nonempty, sorted, and unique")
    for value in source_paths:
        parsed = PurePosixPath(value)
        if (
            not value
            or _SOURCE_PATH.fullmatch(value) is None
            or parsed.is_absolute()
            or str(parsed) != value
            or any(part in ("", ".", "..") for part in parsed.parts)
        ):
            raise GenerationSourceError("generator source path is not canonical and relative")


def _git_environment() -> dict[str, str]:
    """Prevent inherited Git repository selectors from redirecting provenance reads."""

    return {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}


def generation_source_payloads(
    source_root: Path, source_paths: tuple[str, ...]
) -> tuple[tuple[str, bytes], ...]:
    """Read one declared generator's ordered exact-byte source closure."""

    validate_generation_source_paths(source_paths)
    values: list[tuple[str, bytes]] = []
    for relative_path in source_paths:
        path = source_root / relative_path
        try:
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
                raise GenerationSourceError(
                    f"generator source is not a regular non-symlink file: {relative_path}"
                )
            payload = path.read_bytes()
        except GenerationSourceError:
            raise
        except OSError as error:
            raise GenerationSourceError(
                f"generator source is unavailable: {relative_path}"
            ) from error
        values.append((relative_path, payload))
    return tuple(values)


def _git_text(
    source_root: Path, arguments: list[str], git_executable: str
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [git_executable, "--no-replace-objects", "-C", str(source_root), *arguments],
            check=False,
            capture_output=True,
            env=_git_environment(),
            text=True,
            encoding="ascii",
            errors="strict",
        )
    except (OSError, UnicodeError) as error:
        raise GenerationSourceError("cannot inspect generation source Git provenance") from error


def _git_bytes(
    source_root: Path, arguments: list[str], git_executable: str
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            [git_executable, "--no-replace-objects", "-C", str(source_root), *arguments],
            check=False,
            capture_output=True,
            env=_git_environment(),
        )
    except OSError as error:
        raise GenerationSourceError("cannot inspect generation source Git provenance") from error


def _head_revision(source_root: Path, git_executable: str) -> str:
    result = _git_text(source_root, ["rev-parse", "--verify", "HEAD^{commit}"], git_executable)
    if result.returncode != 0:
        raise GenerationSourceError("cannot resolve the exact generation source Git revision")
    revision = result.stdout.strip()
    if _REVISION.fullmatch(revision) is None:
        raise GenerationSourceError("resolved generation source revision is not lowercase 40-hex")
    return revision


def generation_source_record(source_root: Path) -> GenerationSourceRecord:
    """Record the actual checkout commit and dirty state without a file-digest census."""
    root = source_root.resolve(strict=True)
    try:
        executable = selected_executable(root, "git")
    except StagedExecutableError as error:
        raise GenerationSourceError(str(error)) from error
    top = _git_text(root, ["rev-parse", "--show-toplevel"], executable)
    if top.returncode != 0 or Path(top.stdout.strip()).resolve(strict=True) != root:
        raise GenerationSourceError("source record requires the actual Git worktree root")
    status = _git_text(root, ["status", "--porcelain", "--untracked-files=normal"], executable)
    if status.returncode != 0:
        raise GenerationSourceError("cannot inspect the actual source dirty state")
    return {"source_commit": _head_revision(root, executable), "source_dirty": bool(status.stdout)}


def committed_generation_source(
    *,
    source_root: Path,
    supplied_revision: str | None,
    source_paths: tuple[str, ...],
    git_executable: str = "git",
) -> CommittedGenerationSource:
    """Read inputs once and return them only when each byte matches its HEAD blob."""

    validate_generation_source_paths(source_paths)
    revision = _head_revision(source_root, git_executable)
    if supplied_revision is not None:
        if type(supplied_revision) is not str or _REVISION.fullmatch(supplied_revision) is None:
            raise GenerationSourceError("--reference-revision must be lowercase 40-hex")
        if supplied_revision != revision:
            raise GenerationSourceError("--reference-revision does not match source-root HEAD")
    payloads = generation_source_payloads(source_root, source_paths)
    for relative_path, payload in payloads:
        committed = _git_bytes(
            source_root,
            ["cat-file", "blob", f"{revision}:{relative_path}"],
            git_executable,
        )
        if committed.returncode != 0:
            raise GenerationSourceError(
                f"declared generation input is absent from the reference revision: {relative_path}"
            )
        if committed.stdout != payload:
            raise GenerationSourceError(
                f"declared generation input differs from the reference revision: {relative_path}"
            )
    # One backend-free Git primitive is shared with build/result input capture. It
    # binds original names and modes as well as bytes; no digest stands in for a tree.
    try:
        captured = verified_input_tree(
            source_root,
            source_paths,
            revision=revision,
            verify_worktree=True,
            git_executable=None if git_executable == "git" else Path(git_executable),
        )
    except SourceInputError as error:
        raise GenerationSourceError(str(error)) from error
    return CommittedGenerationSource(revision, payloads, captured.tree)


def require_public_generation_source(
    source_root: Path,
    public_commit: str | None,
    expected_tree: str,
    source_paths: tuple[str, ...],
) -> None:
    """A public locator is optional, but when designated must bind the same consumed inputs."""
    if public_commit is None:
        return
    try:
        public = verified_input_tree(
            source_root, source_paths, revision=public_commit, verify_worktree=False
        )
    except SourceInputError as error:
        raise GenerationSourceError(str(error)) from error
    if public.tree != expected_tree:
        raise GenerationSourceError(
            "explicit public snapshot differs from consumed generation inputs"
        )


__all__ = [
    "CommittedGenerationSource",
    "GenerationSourceError",
    "GenerationSourceRecord",
    "committed_generation_source",
    "generation_source_payloads",
    "generation_source_record",
    "input_tree_file",
    "project_consumed_versions",
    "python_project_inputs",
    "untracked_input_candidates",
    "validate_generation_source_paths",
    "verified_input_tree",
]
