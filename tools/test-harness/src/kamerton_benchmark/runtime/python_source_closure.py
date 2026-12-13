"""Python engine consumed-source closure and Git boundary authentication."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from kamerton_smoke.python_layout import PythonLayoutError, resolve_python_producer_package
from kamerton_smoke.shared_code_map import is_non_python_shared_code_path

from .benchmark_source_tree import (
    REGULAR_BLOB_MODES,
    BenchmarkSourceError,
    index_entries,
    tree_entries,
    untracked_input_candidates,
    validate_consumed_paths,
)


@dataclass(frozen=True, slots=True)
class _PythonScope:
    required_files: frozenset[str]
    pinned_files: frozenset[str]
    owned_dirs: tuple[str, ...]
    boundary_dirs: frozenset[str]


def _scope_ancestors(paths: Iterable[str]) -> frozenset[str]:
    ancestors: set[str] = set()
    for target in paths:
        for parent in PurePosixPath(target).parents:
            as_posix = parent.as_posix()
            if as_posix != ".":
                ancestors.add(as_posix)
    return frozenset(ancestors)


def _python_scope(engine_id: str, layout: Mapping[str, object]) -> _PythonScope:
    try:
        resolved = resolve_python_producer_package(engine_id, layout)
    except PythonLayoutError as error:
        raise BenchmarkSourceError(str(error)) from error
    pkg_root = resolved.production_root
    validate_consumed_paths((pkg_root,))
    native_src = PurePosixPath(pkg_root).parent
    owned_dirs = (
        "canonical-reference/src",
        str(native_src),
        "src/python/shared/src",
        "tools/test-harness/src",
        "tools/quality/src",
        "requirements",
    )
    versions_file = resolved.versions_path
    validate_consumed_paths((versions_file,))
    pinned_files = frozenset(
        {
            ".python-version",
            "pyproject.toml",
            "canonical-reference/pyproject.toml",
            (native_src.parent / "pyproject.toml").as_posix(),
        }
    )
    required_files = frozenset(
        {
            "spec/python-package-layout.json",
            "spec/quality-gates.json",
            versions_file,
        }
    )
    boundary_dirs = frozenset(owned_dirs) | _scope_ancestors(
        (*required_files, *pinned_files, *owned_dirs)
    )
    return _PythonScope(required_files, pinned_files, owned_dirs, boundary_dirs)


def _is_python_producer_path(path: str, owned_dirs: tuple[str, ...]) -> bool:
    return not is_non_python_shared_code_path(path) and any(
        path.startswith(f"{owner}/") for owner in owned_dirs
    )


def _select_scoped_paths(entries: Iterable[tuple[str, bool]], scope: _PythonScope) -> list[str]:
    selected: list[str] = []
    for item, valid_regular in entries:
        if item in scope.boundary_dirs:
            raise BenchmarkSourceError(f"unsupported Git entry at Python source boundary: {item}")
        if not (
            item in scope.required_files
            or item in scope.pinned_files
            or _is_python_producer_path(item, scope.owned_dirs)
        ):
            continue
        if not valid_regular:
            raise BenchmarkSourceError(f"unsupported Git entry in Python source closure: {item}")
        selected.append(item)
    return selected


def python_project_inputs(
    root: Path,
    engine_id: str,
    layout: Mapping[str, object],
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """Independently compute the consumed source closure for one Python engine."""
    scope = _python_scope(engine_id, layout)
    if source_tree is None:
        for candidate in untracked_input_candidates(root, git_executable=git_executable):
            normalized = candidate.rstrip("/")
            if normalized in scope.boundary_dirs or (
                "__pycache__" not in PurePosixPath(normalized).parts
                and _is_python_producer_path(normalized, scope.owned_dirs)
            ):
                raise BenchmarkSourceError(f"uncommitted Python source file: {candidate}")
        selected_paths = _select_scoped_paths(
            (
                (rel_path, stage == "0" and mode in REGULAR_BLOB_MODES)
                for rel_path, mode, stage in index_entries(root, git_executable=git_executable)
            ),
            scope,
        )
    else:
        selected_paths = _select_scoped_paths(
            (
                (rel_path, kind == "blob" and mode in REGULAR_BLOB_MODES)
                for rel_path, (mode, kind, _oid) in tree_entries(
                    root, source_tree, git_executable=git_executable
                ).items()
            ),
            scope,
        )
    closure = set(scope.required_files) | set(selected_paths)
    return validate_consumed_paths(tuple(sorted(closure, key=lambda item: item.encode("utf-8"))))


__all__ = ["python_project_inputs"]
