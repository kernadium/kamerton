"""Replay build-owned Rust dep-info, not a maintained consumed-source vector."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from .make_dependencies import parse_make_dependencies
from .source_inputs import (
    SourceInputError,
    input_tree_file,
    verified_input_tree,
    verify_input_tree_object,
)

RECEIPT_SCHEMA = "kamerton.rust-compiler-inputs/v1"


def parse_dep_info(text: str, working_directory: Path) -> tuple[Path, ...]:
    """Decode compiler-emitted Make rules without consulting a filesystem."""
    values = parse_make_dependencies(text)
    return tuple(Path(os.path.normpath(working_directory / value)) for value in values)


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SourceInputError("Rust compiler evidence is not an object")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise SourceInputError("Rust compiler evidence text is malformed")
    return value


def _relative(value: object) -> str:
    path = _text(value)
    if (
        Path(path).is_absolute()
        or "\\" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
        or any(character in path for character in "\r\n")
    ):
        raise SourceInputError("Rust compiler evidence path is not canonical and relative")
    return path


def _paths(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise SourceInputError("Rust compiler evidence paths are not an array")
    paths = tuple(_relative(path) for path in value)
    if paths != tuple(sorted(set(paths), key=lambda path: path.encode("utf-8"))):
        raise SourceInputError("Rust compiler evidence paths are not sorted and unique")
    return paths


def _regular(root: Path, path: str) -> bytes:
    candidate = root / path
    if (
        candidate.resolve(strict=True) != root.resolve(strict=True) / path
        or not candidate.is_file()
    ):
        raise SourceInputError("Rust compiler evidence is not a regular unsymlinked file")
    return candidate.read_bytes()


def _compiler_paths(receipt: dict[str, Any], root: Path | None) -> set[str]:
    origin = Path(_text(receipt["repository_root"]))
    workspace = origin / _relative(receipt["workspace_root"])
    outputs = origin / _relative(receipt["target_directory"])
    if not origin.is_absolute() or os.path.normpath(origin) != str(origin):
        raise SourceInputError("Rust compiler evidence repository root is not canonical")
    units = receipt["compiler_units"]
    if not isinstance(units, list) or not units:
        raise SourceInputError("Rust compiler evidence omitted compiler units")
    paths: set[str] = set()
    dep_infos: set[str] = set()
    for value in units:
        unit = _object(value)
        if set(unit) != {"path", "content"}:
            raise SourceInputError("Rust compiler dep-info fields differ")
        path, content = _relative(unit["path"]), _text(unit["content"])
        if path in dep_infos or not (origin / path).is_relative_to(outputs):
            raise SourceInputError("Rust compiler dep-info identity is repeated or outside outputs")
        dep_infos.add(path)
        if root is not None and _regular(root, path) != content.encode("utf-8"):
            raise SourceInputError("Rust compiler dep-info changed after the native build")
        for dependency in parse_dep_info(content, workspace):
            if dependency.is_relative_to(origin) and not dependency.is_relative_to(outputs):
                paths.add(_relative(dependency.relative_to(origin).as_posix()))
    return paths


def receipt_paths(receipt: dict[str, Any], *, root: Path | None = None) -> tuple[str, ...]:
    """Derive the exact closure from captured compiler rules plus observed build inputs."""
    fields = {
        "schema",
        "engine_id",
        "build_index",
        "argv",
        "repository_root",
        "workspace_root",
        "target_directory",
        "source_tree",
        "compiler_units",
        "build_inputs",
        "files",
    }
    if set(receipt) != fields or receipt["schema"] != RECEIPT_SCHEMA:
        raise SourceInputError("Rust compiler receipt fields or schema differ")
    paths = tuple(
        sorted(
            _compiler_paths(receipt, root) | set(_paths(receipt["build_inputs"])),
            key=lambda path: path.encode("utf-8"),
        )
    )
    if not paths or set(_object(receipt["files"])) != set(paths):
        raise SourceInputError("Rust compiler receipt file identities differ from native inputs")
    for value in receipt["files"].values():
        identity = _object(value)
        if (
            set(identity) != {"byte_count", "sha256"}
            or type(identity["byte_count"]) is not int
            or identity["byte_count"] < 0
            or not isinstance(identity["sha256"], str)
            or re.fullmatch("[0-9a-f]{64}", identity["sha256"]) is None
        ):
            raise SourceInputError("Rust compiler receipt file identity is malformed")
    return paths


def verify_compiler_receipt(
    repository: Path,
    receipt: dict[str, Any],
    *,
    source_tree: str | None = None,
    git_executable: Path | None = None,
) -> tuple[str, ...]:
    """Authenticate current native data or replay retained proof using immutable Git bytes."""
    paths = receipt_paths(receipt, root=repository if source_tree is None else None)
    tree = _text(receipt["source_tree"])
    if source_tree is None:
        if verified_input_tree(repository, paths, git_executable=git_executable).tree != tree:
            raise SourceInputError("Rust compiler receipt no longer identifies the committed build")
    else:
        if source_tree != tree:
            raise SourceInputError("retained Rust compiler receipt and claimed source tree differ")
        verify_input_tree_object(repository, tree, paths, git_executable=git_executable)
    files = _object(receipt["files"])
    for path in paths:
        payload = (
            _regular(repository, path)
            if source_tree is None
            else input_tree_file(repository, tree, path, git_executable=git_executable)
        )
        if files[path] != {
            "byte_count": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }:
            raise SourceInputError("Rust compiler receipt source identity is stale or incomplete")
    return paths
