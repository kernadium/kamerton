"""Read original hash-bound part records; no language workflow dependency."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from ..coverage_evidence import coverage_raw_reuse
from ..coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from ..development.development_runtime import RuntimeIdentity, runtime_identity
from ..gate_registry import load_json_object

if TYPE_CHECKING:
    from ..coverage_evidence.coverage_raw_reuse import CoveragePart


def record(part: CoveragePart, name: str) -> Path:
    value = part.records.get(name)
    if value is None or value not in part.artifacts:
        raise CoverageArtifactError(f"coverage part record is absent: {name}")
    path = Path(value)
    if (
        path.is_symlink()
        or not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest() != part.artifacts[value]
    ):
        raise CoverageArtifactError(f"coverage part record changed: {name}")
    return path


def source_proof(part: CoveragePart) -> RuntimeIdentity:
    before = load_json_object(record(part, "before"))
    after = load_json_object(record(part, "after"))
    if before.get("schema") != "kamerton.coverage-part-execution/v1":
        raise CoverageArtifactError("coverage part genuine before observation is absent")
    if any(before.get(key) != part.attempt[key] for key in ("source_commit", "source_tree")):
        raise CoverageArtifactError("coverage part source attempt differs from execution")
    first, last = runtime_identity(before.get("before")), runtime_identity(after.get("after"))
    if not first.observed() or first != last:
        raise CoverageArtifactError("coverage part runtime changed or is unavailable")
    return first


def historical_bytes(root: Path, commit: str, relative: str) -> bytes:
    result = subprocess.run(
        (coverage_raw_reuse._source_git_host(root).as_posix(), "show", f"{commit}:{relative}"),
        cwd=root,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise CoverageArtifactError("coverage part original source object is unavailable")
    return result.stdout


def require_current(part: CoveragePart, root: Path, runtime: RuntimeIdentity) -> None:
    """Unknown versions can describe fresh work, never authorize historical reuse."""
    source, dirty = coverage_raw_reuse.reuse_source_identity(
        root, coverage_raw_reuse._source_git_host(root)
    )
    if (
        dirty
        or (part.attempt["source_commit"], part.attempt["source_tree"]) != tuple(source[1:])
        or source_proof(part) != runtime
    ):
        raise CoverageArtifactError("fresh coverage part current context differs")
