"""Content identities for the declared fixture-recording source and contract snapshot.

This is a bounded source snapshot, not an exhaustive execution read-set or numerical
qualification. Host observations in the recorded output remain observations of that run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from referencing import Registry, Resource

SOURCE_SCOPES = (
    ("tools/test-harness/src", "*.py"),
    ("canonical-reference/src", "*.py"),
    ("src/python/shared/src", "*.py"),
    ("spec/decisions", "*.json"),
    ("benchmarks/schemas", "*.json"),
)
REQUIRED_INPUTS = (
    "tools/benchmark-tui/scripts/record_fixtures.py",
    "tools/benchmark-tui/scripts/recording_identity.py",
    "tools/benchmark-tui/scripts/assembled_report.py",
    "spec/engines.json",
    "tools/benchmark-tui/tests/plans/dotnet-educational-forward.json",
    "tools/benchmark-tui/tests/plans/dotnet-optimized-forward.json",
    "tools/benchmark-tui/tests/plans/dotnet-optimized-ordinary-train.json",
    "tools/benchmark-tui/tests/plans/fixture-workload.json",
)


def schema_registry(schema_directory: Path) -> Registry[object]:
    """Load every published JSON schema with an explicit $id into one referencing registry."""
    registry: Registry[object] = Registry()
    for path in sorted(schema_directory.glob("*.schema.json")):
        document = json.loads(path.read_text())
        schema_id = document.get("$id")
        if isinstance(schema_id, str):
            registry = registry.with_resource(schema_id, Resource.from_contents(document))
    return registry


def recording_source_snapshot(root: Path) -> dict[str, str]:
    """Hash every declared source/contract input, refusing missing or symlinked inputs."""
    paths = {root / relative for relative in REQUIRED_INPUTS}
    for relative, pattern in SOURCE_SCOPES:
        directory = root / relative
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"recording source scope is not a regular directory: {relative}")
        if any(path.is_symlink() for path in directory.rglob("*")):
            raise ValueError(f"recording source scope contains a symlink: {relative}")
        candidates = tuple(directory.rglob(pattern))
        if not candidates:
            raise ValueError(f"recording source scope is empty: {relative}")
        paths.update(candidates)
    result: dict[str, str] = {}
    for path in sorted(paths):
        relative_path = path.relative_to(root)
        if any((root / parent).is_symlink() for parent in (relative_path, *relative_path.parents)):
            raise ValueError(f"recording source traverses a symlink: {relative_path}")
        if not path.is_file():
            raise ValueError(f"recording source is not a regular file: {relative_path}")
        result[relative_path.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result
