"""Explicit synthetic builder inputs; these declarations are not production build evidence."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from fixture_git_support import (
    fixture_git_executable as _git_executable,
)
from fixture_git_support import stage_fixture_git
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.runtime.source_binding import capture_source_binding

__all__ = ["_git_executable", "stage_fixture_git"]

_MINIMUM_SOURCE_QUERY_FIELDS = 2
RUNTIME_LOCK_PATH = "requirements/runtime.lock"


def permit_source_git_only(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Permit immutable source-object replay, never engine or hardware execution."""
    original_popen = subprocess.Popen
    source_queries: list[tuple[str, ...]] = []

    def source_git_only(
        argv: Sequence[str],
        *,
        stdin: int | None = None,
        stdout: int | None = None,
        stderr: int | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.Popen[bytes]:
        assert argv, "source replay Git command is empty"
        assert Path(argv[0]).resolve() == _git_executable().resolve(), (
            "independent replay attempted a non-Git process"
        )
        protections = ("--no-optional-locks", "--no-replace-objects", "-C")
        arguments = tuple(argv[1:])
        assert arguments[: len(protections)] == protections, "source replay Git protections differ"
        query = arguments[len(protections) :]
        assert len(query) >= _MINIMUM_SOURCE_QUERY_FIELDS, (
            "source replay Git worktree or query is absent"
        )
        worktree, command, *_ = query
        root = Path(worktree)
        assert root.is_absolute() and root.is_dir() and root.resolve() == root, (
            "source replay worktree is not a resolved directory"
        )
        assert command in {"rev-parse", "ls-tree", "cat-file", "hash-object", "mktree"}, (
            "source replay subcommand is not an immutable object query"
        )
        source_queries.append(tuple(argv))
        return original_popen(argv, stdin=stdin, stdout=stdout, stderr=stderr, env=env)

    monkeypatch.setattr(subprocess, "Popen", source_git_only)
    return source_queries


def synthetic_source_identity(
    _root: Path,
    *,
    engine_id: str,
    git_executable: Path | None = None,
    standalone_cpu: bool = False,
) -> JsonObject:
    """Complete explicit test-only source projection, never an observed production read set."""
    del standalone_cpu
    assert engine_id, "the fake source caller must name its engine owner"
    assert git_executable is None or isinstance(git_executable, Path)
    return {
        "source_commit": "a" * 40,
        "source_tree": "b" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["synthetic-only-input"],
        "spec_versions": {"synthetic_fixture": "TEST_ONLY_synthetic_v1"},
        "file_format_versions": {},
        "protocol_versions": {},
    }


def committed_synthetic_source_identity(
    root: Path,
    *,
    engine_id: str,
    git_executable: Path | None = None,
    standalone_cpu: bool = False,
) -> JsonObject:
    """Capture real Git objects for the explicit fake-builder read set, not a real build."""
    return capture_source_binding(
        root,
        engine_id,
        git_executable=git_executable or _git_executable(),
        standalone_cpu=standalone_cpu,
    )


def _declare_python_package(root: Path, engine: str, layout: JsonObject) -> None:
    """Plant a real discoverable test package instead of a manual production input vector."""
    package = engine.removeprefix("python_")
    production = f"src/python/{package}/src/kamerton_{package}"
    engines = require_array(layout.setdefault("engines", []), "synthetic Python engines")
    row = next(
        (
            require_object(value, "engine")
            for value in engines
            if require_object(value, "engine")["engine_id"] == engine
        ),
        None,
    )
    if row is None:
        row = {"engine_id": engine}
        engines.append(row)
    row["package"] = {"production_root": production}
    module = root / production / "__init__.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_bytes(b'"""Synthetic source custody fixture; no engine execution."""\n')


def declare_synthetic_inputs(root: Path, engine: str, paths: tuple[str, ...] = ()) -> None:
    """Explicit fake-builder read set only; never a real family build declaration."""
    family = engine.split("_", 1)[0]
    registry_path = root / "spec/quality-gates.json"
    registry = load_json(registry_path, "synthetic input owners")
    components = require_array(registry["components"], "synthetic components")
    row = next(
        (
            require_object(value, "owner")
            for value in components
            if require_object(value, "owner")["component_id"] == engine
        ),
        None,
    )
    if row is None:
        row = {"component_id": engine, "gates": {}}
        components.append(row)
    row["path"] = (
        "src/" + family + ("/" + engine.removeprefix("python_") if family == "python" else "")
    )
    registry_path.write_bytes(canonical_json_bytes(registry))
    layout_path = "spec/" + family + "-package-layout.json"
    versions_path = "spec/assets/consumed-versions.json"
    (root / versions_path).parent.mkdir(parents=True, exist_ok=True)
    (root / versions_path).write_bytes(
        canonical_json_bytes(
            {
                "spec_versions": {"synthetic_fixture": "TEST_ONLY_synthetic_v1"},
                "file_format_versions": {},
                "protocol_versions": {},
            }
        )
    )
    layout = (
        load_json(root / layout_path, "synthetic layout") if (root / layout_path).exists() else {}
    )
    declarations = require_object(
        layout.setdefault("consumed_inputs", {}), "synthetic declarations"
    )
    input_paths = list[JsonValue](
        sorted({layout_path, versions_path, "spec/quality-gates.json", *paths})
    )
    declaration: JsonObject = {
        "versions_path": versions_path,
        "version_keys": {
            "spec_versions": ["synthetic_fixture"],
            "file_format_versions": [],
            "protocol_versions": [],
        },
    }
    if family == "python":
        assert all(path.startswith("requirements/") for path in paths), (
            "synthetic Python dependency inputs must use the native requirements root"
        )
        _declare_python_package(root, engine, layout)
    else:
        declaration["paths"] = input_paths
    declarations[engine] = declaration
    (root / layout_path).write_bytes(canonical_json_bytes(layout))
