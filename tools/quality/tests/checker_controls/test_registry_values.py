"""Literal registry value, command and contained-path refusal controls."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.gate_registry import (
    RegistryError,
    contained_path,
    load_json_object,
    require_exact_fields,
    require_literal_argv,
    require_literal_commands,
    require_string,
)


@pytest.mark.parametrize(
    "contents",
    ("[1]", "{", '{"value":NaN}'),
    ids=("non-object", "invalid-json", "nonfinite-constant"),
)
def test_should_reject_document_when_json_is_not_one_object(tmp_path: Path, contents: str) -> None:
    # Given: Registry bytes that do not encode one JSON object.
    path = tmp_path / "registry.json"
    path.write_text(contents, encoding="utf-8")
    # When: The strict JSON-object loader reads the malformed document.
    with pytest.raises(RegistryError):
        # Then: The loader rejects the non-object registry shape.
        load_json_object(path)


def test_should_reject_document_when_json_path_is_missing(tmp_path: Path) -> None:
    # Given: A registry path that does not exist.
    path = tmp_path / "missing.json"
    # When: The strict JSON-object loader opens the missing path.
    with pytest.raises(RegistryError, match="cannot read JSON object"):
        # Then: The loader reports the missing registry document.
        load_json_object(path)


def test_should_report_field_delta_when_object_shape_differs() -> None:
    # Given: Expected and observed object shapes with different fields.
    document = {"present": object(), "extra": object()}
    # When: The field-shape validator compares both objects.
    with pytest.raises(RegistryError, match=r"missing=.*required.*extra=.*extra"):
        # Then: Validation reports the exact missing and extra fields.
        require_exact_fields(document, frozenset({"present", "required"}), "fixture")


@pytest.mark.parametrize(
    "value",
    ("", "contains\0nul", 7),
    ids=("empty", "nul", "non-string"),
)
def test_should_reject_identifier_when_string_is_not_literal(value: object) -> None:
    # Given: A candidate that is not a valid literal identifier string.
    candidate = value
    # When: Literal-identifier validation examines the candidate.
    with pytest.raises(RegistryError, match="nonempty NUL-free string"):
        # Then: Validation rejects the nonliteral identifier.
        require_string(candidate, "identifier")


@pytest.mark.parametrize(
    "value",
    ([], "python -V", [""], ["python", "bad\0argument"]),
    ids=("empty", "scalar", "empty-argument", "nul-argument"),
)
def test_should_reject_command_when_argv_is_not_literal(value: object) -> None:
    # Given: A candidate that is not a valid literal argv sequence.
    candidate = value
    # When: Literal-command validation examines the candidate.
    with pytest.raises(RegistryError, match=r"literal argv|nonempty NUL-free"):
        # Then: Validation rejects the malformed command arguments.
        require_literal_argv(candidate, "command")


@pytest.mark.parametrize(
    "value",
    (
        "python -V",
        [],
        ["python", "-V"],
        [[]],
        ["python"],
        [["python", 7]],
        [["python", ""]],
        [["python", "bad\0argument"]],
        [{"argv": ["python", "-V"]}],
    ),
    ids=(
        "scalar",
        "empty-commands",
        "flat-argv",
        "empty-argv",
        "scalar-command",
        "non-string-argument",
        "empty-argument",
        "nul-argument",
        "command-object",
    ),
)
def test_should_reject_gate_when_command_sequence_is_not_literal(value: object) -> None:
    # Given: one malformed or flat-argv gate command sequence
    # When: the strict outer command validator examines it
    with pytest.raises(RegistryError, match=r"literal argv|nonempty|NUL-free"):
        # Then: no compatibility union or object wrapper is admitted
        require_literal_commands(value, "gate")


@pytest.mark.parametrize(
    "raw_path",
    ("../escape", "/absolute"),
    ids=("parent", "absolute"),
)
def test_should_reject_path_when_registry_path_is_not_contained(
    tmp_path: Path, raw_path: str
) -> None:
    # Given: A repository root and a parent-relative or absolute registry path.
    repository_root = tmp_path / "repository"
    repository_root.mkdir()
    # When: Path containment validation resolves the candidate path.
    with pytest.raises(RegistryError, match="contained relative path"):
        # Then: Validation rejects the noncontained registry path.
        contained_path(repository_root, raw_path, "component")


def test_should_reject_path_when_symlink_resolves_outside_repository(tmp_path: Path) -> None:
    # Given: A repository symlink whose target lies outside the repository.
    repository_root = tmp_path / "repository"
    repository_root.mkdir()
    (repository_root / "alias").symlink_to(tmp_path, target_is_directory=True)
    # When: Path containment validation resolves the symlink.
    with pytest.raises(RegistryError, match="escapes repository root"):
        # Then: Validation rejects the escaped symlink target.
        contained_path(repository_root, "alias", "component")
