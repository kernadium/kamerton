"""Stdlib-only fixture Git resolution and local test-tools locator staging."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_TEST_TOOLS_RELATIVE = Path("build/coverage/tmp/test-tools.json")
_TEST_TOOLS_SCHEMA = "kamerton.coverage-test-tools/v1"
_REQUIRED_LOCATOR_FIELDS = frozenset({"schema", "git_executable"})
_OPTIONAL_LOCATOR_FIELDS = frozenset({"julia_executable", "node_executable", "rust"})


def _parse_unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key in staged test tools locator: {key}")
        result[key] = value
    return result


def _validated_binary(candidate: Path, *, allow_symlink: bool) -> Path:
    if not allow_symlink and (not candidate.is_absolute() or candidate.is_symlink()):
        raise ValueError(f"staged tool executable is not a resolved binary: {candidate}")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"staged tool executable is not a resolved binary: {candidate}") from error
    if (
        not resolved.is_absolute()
        or (not allow_symlink and resolved != candidate)
        or not resolved.is_file()
        or not os.access(resolved, os.X_OK)
    ):
        raise ValueError(f"staged tool executable is not a resolved binary: {candidate}")
    return resolved


def _validated_locator_hosts(document: object, locator: Path) -> Path:
    if (
        not isinstance(document, dict)
        or not _REQUIRED_LOCATOR_FIELDS.issubset(document)
        or bool(set(document) - _REQUIRED_LOCATOR_FIELDS - _OPTIONAL_LOCATOR_FIELDS)
        or document.get("schema") != _TEST_TOOLS_SCHEMA
        or ("rust" in document and not isinstance(document["rust"], dict))
    ):
        raise ValueError(f"staged git locator schema is invalid: {locator}")
    resolved_hosts: dict[str, Path] = {}
    for field in set(document) - {"schema", "rust"}:
        value = document[field]
        if not isinstance(value, str):
            raise ValueError(f"staged git locator schema is invalid: {locator}")
        resolved_hosts[field] = _validated_binary(Path(value), allow_symlink=False)
    return resolved_hosts["git_executable"]


def fixture_git_executable() -> Path:
    discovered = shutil.which("git")
    if discovered is not None:
        return _validated_binary(Path(discovered), allow_symlink=True)
    locator = _REPOSITORY_ROOT / _TEST_TOOLS_RELATIVE
    if locator.is_symlink() or not locator.is_file():
        raise ValueError(f"staged git locator is missing: {locator}")
    try:
        document = json.loads(
            locator.read_text(encoding="utf-8"),
            object_pairs_hook=_parse_unique_object,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"staged git locator JSON is invalid: {locator}") from error
    return _validated_locator_hosts(document, locator)


def stage_fixture_git(root: Path) -> None:
    exclude = root / ".git/info/exclude"
    entry = "/" + _TEST_TOOLS_RELATIVE.as_posix()
    if entry not in exclude.read_text(encoding="utf-8").splitlines():
        with exclude.open("a", encoding="utf-8") as stream:
            stream.write("\n" + entry + "\n")
    locator = root / _TEST_TOOLS_RELATIVE
    locator.parent.mkdir(parents=True, exist_ok=True)
    if locator.is_symlink() or (locator.exists() and not locator.is_file()):
        raise ValueError(f"unsafe staged git locator path: {locator}")
    payload = json.dumps(
        {
            "git_executable": fixture_git_executable().as_posix(),
            "schema": _TEST_TOOLS_SCHEMA,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    locator.write_bytes(payload)
