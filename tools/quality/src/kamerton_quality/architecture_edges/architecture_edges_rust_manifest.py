"""Cargo dependency declarations used by the Rust architecture-unit audit."""

from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import cast

_DEPENDENCY_SECTIONS = ("dependencies", "build-dependencies", "dev-dependencies")


def _declarations(table: object) -> Iterator[tuple[str, Mapping[str, object]]]:
    if isinstance(table, dict):
        for name, raw in cast(dict[str, object], table).items():
            yield name, cast(Mapping[str, object], raw) if isinstance(raw, dict) else {}


def _manifest_dependencies(
    manifest: Path, workspace_table: Mapping[str, object]
) -> Iterator[tuple[str, str | None]]:
    """Yield (import name, resolved path dependency or None) for every declared dependency."""

    document = tomllib.loads(manifest.read_text(encoding="utf-8"))
    targets = document.get("target", {})
    tables = [document, *targets.values()] if isinstance(targets, dict) else [document]
    for table in tables:
        for section in _DEPENDENCY_SECTIONS:
            yield from _dependency_table(manifest, table.get(section), workspace_table)


def _dependency_table(
    manifest: Path, table: object, workspace_table: Mapping[str, object]
) -> Iterator[tuple[str, str | None]]:
    for name, raw in _declarations(table):
        declaration = raw
        if raw.get("workspace") is True:
            inherited = workspace_table.get(name, {})
            declaration = (
                cast(Mapping[str, object], inherited) if isinstance(inherited, dict) else {}
            )
        package = cast(str, declaration.get("package", name))
        path = declaration.get("path")
        resolved = (manifest.parent / cast(str, path)).resolve().as_posix() if path else None
        yield package.replace("-", "_"), resolved


def _manifest_line(manifest: Path, name: str) -> int:
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip().startswith((f"{name} ", f"{name}=", f"{name}.", f'"{name}"')):
            return number
    return 1
