"""Configured native roof-probe source identity; no device or benchmark imports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from .source_inputs import (
    SourceInputError,
    input_tree_file,
    verified_input_tree,
    verify_input_tree_object,
)

DECLARATION = "tools/test-harness/probes/hardware_limits/cmake/source-inputs.json"
SOURCE_IDENTITY_HEADER = "source_identity_build.hpp"
SOURCE_IDENTITY_TEMPLATE = (
    "tools/test-harness/probes/hardware_limits/common/source_identity_build.hpp.in"
)
_SCHEMAS = "tools/test-harness/src/kamerton_benchmark/hardware_limits/probe_schemas/"
_CATEGORIES = ("spec_versions", "file_format_versions", "protocol_versions")
# Git's SHA-1 object identity has forty lowercase hexadecimal digits.
_SHA1_HEX_LENGTH = 40
_FIELDS = frozenset(
    ("source_commit", "source_tree", "source_object_format", "source_input_paths", *_CATEGORIES)
)
_PROFILES = frozenset(
    (
        "cpu-tests-off",
        "cpu-tests-on",
        *(f"rocm-gpu-{gpu}-tests-{tests}" for gpu in ("off", "on") for tests in ("off", "on")),
    )
)


def _declarations(root: Path, tree: str | None) -> dict[str, object]:
    payload = (
        (root / DECLARATION).read_bytes()
        if tree is None
        else input_tree_file(root, tree, DECLARATION)
    )
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise SourceInputError("native probe input declaration is not an object")
    if not set(value) <= _PROFILES:
        raise SourceInputError("native probe input declaration has an unknown profile")
    return cast(dict[str, object], value)


def _profile(root: Path, profile: str, tree: str | None) -> dict[str, object]:
    value = _declarations(root, tree).get(profile)
    if not isinstance(value, dict) or set(value) != {"paths", "compiled_paths", "report_schema"}:
        raise SourceInputError("native probe configured profile is unknown or malformed")
    return cast(dict[str, object], value)


def _paths(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or any(type(path) is not str for path in value):
        raise SourceInputError("native probe configured input list is absent or malformed")
    paths = tuple(cast(list[str], value))
    if paths != tuple(sorted(set(paths), key=lambda path: path.encode("utf-8"))):
        raise SourceInputError("native probe configured inputs are not bytewise sorted and unique")
    return paths


def _versions(root: Path, declaration: dict[str, object], tree: str | None) -> dict[str, object]:
    schema_path = declaration["report_schema"]
    if schema_path not in (
        _SCHEMAS + "cpu-roof-probe-report.schema.json",
        _SCHEMAS + "roof-probe-report.schema.json",
    ):
        raise SourceInputError("native probe report meaning is unknown")
    if schema_path not in _paths(declaration["paths"]):
        raise SourceInputError("native probe report schema is absent from configured inputs")
    payload = (
        (root / schema_path).read_bytes()
        if tree is None
        else input_tree_file(root, tree, schema_path)
    )
    schema = json.loads(payload)
    return {
        "spec_versions": {"diagnostic_policy": schema["properties"]["policy_id"]["const"]},
        "file_format_versions": {"native_report": schema["$id"]},
        "protocol_versions": {},
    }


def configured_probe_source(
    root: Path, profile: str, compiled_paths: tuple[str, ...]
) -> tuple[dict[str, object], bool]:
    """Capture only the selected configured target/profile, never a family union."""
    declaration = _profile(root, profile, None)
    paths = _paths(declaration["paths"])
    if compiled_paths != _paths(declaration["compiled_paths"]):
        raise SourceInputError("native probe configured target sources differ from declaration")
    try:
        source = verified_input_tree(root, paths)
    except SourceInputError:
        # A dirty development build is usable for HOST controls, not report publication.
        return {}, False
    original = _profile(root, profile, source.tree)
    if declaration != original:
        raise SourceInputError("native probe source declaration changed during capture")
    return {
        "source_commit": None,
        "source_tree": source.tree,
        "source_object_format": source.object_format,
        "source_input_paths": list(paths),
        **_versions(root, original, source.tree),
    }, True


def verify_probe_source(root: Path, source: object, target: str) -> dict[str, object]:
    """Replay the original Git inputs and exact source-owned profile projection."""
    if not isinstance(source, dict) or set(source) != _FIELDS:
        raise SourceInputError("native probe source metadata does not have seven closed fields")
    observed = cast(dict[str, object], source)
    tree = observed["source_tree"]
    if not isinstance(tree, str) or observed["source_commit"] is not None:
        raise SourceInputError("native probe tree or unverified public commit is invalid")
    paths = _paths(observed["source_input_paths"])
    verify_input_tree_object(root, tree, paths)
    object_format = "sha1" if len(tree) == _SHA1_HEX_LENGTH else "sha256"
    if observed["source_object_format"] != object_format:
        raise SourceInputError("native probe source object format differs from its tree")
    candidates = _declarations(root, tree)
    for name in candidates:
        if not name.startswith(target + "-") or name.startswith("rocm-gpu-off-"):
            continue
        declaration = _profile(root, name, tree)
        if paths != _paths(declaration["paths"]):
            continue
        expected = {
            "source_commit": None,
            "source_tree": tree,
            "source_object_format": object_format,
            "source_input_paths": list(paths),
            **_versions(root, declaration, tree),
        }
        if observed != expected:
            raise SourceInputError(
                "native probe source projection differs from authenticated build inputs"
            )
        return expected
    raise SourceInputError("native probe report does not match an executable configured profile")
