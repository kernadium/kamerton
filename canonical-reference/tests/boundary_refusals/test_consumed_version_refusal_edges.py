"""Consumed-version refusals: generation metadata, pair grammar, declaration bytes and records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from kamerton_canonical.configuration import consumed_versions as versions_module
from kamerton_canonical.configuration.consumed_versions import (
    ConsumedVersions,
    consumed_versions_from_document,
    current_consumed_versions,
    initialization_record_versions,
    require_consumed_versions,
    require_generation_metadata,
    snapshot_record_versions,
)
from kamerton_canonical.errors import CanonicalReferenceError

_TREE = "1" * 40
_VersionPairs = tuple[tuple[str, str], ...]


@pytest.mark.parametrize(
    ("tree", "public_commit", "exact_versions", "message"),
    [
        pytest.param(1, None, True, "reference_source_tree", id="non-string-tree"),
        pytest.param("A" * 40, None, True, "reference_source_tree", id="uppercase-tree"),
        pytest.param(_TREE, 1, True, "reference_public_commit", id="non-string-public-commit"),
        pytest.param(_TREE, "2" * 39, True, "reference_public_commit", id="short-public-commit"),
        pytest.param(_TREE, None, False, "exact consumed semantic", id="plain-version-document"),
    ],
)
def test_should_refuse_generation_metadata_when_an_identity_or_version_map_is_malformed(
    tree: object, public_commit: object, exact_versions: bool, message: str
) -> None:
    # Given: the current semantic maps, or their plain document projection instead of the record.
    current = current_consumed_versions()
    versions: object = current if exact_versions else current.document()
    # When: generation metadata is validated before any source identity is trusted.
    # Then: each malformed identity or untyped map is refused with its own reason.
    with pytest.raises(CanonicalReferenceError, match=message):
        require_generation_metadata(tree, public_commit, versions)


@pytest.mark.parametrize(
    "public_commit",
    [
        pytest.param(None, id="private-generation-without-public-commit"),
        pytest.param("3" * 40, id="designated-public-commit"),
    ],
)
def test_should_admit_generation_metadata_when_tree_commit_and_versions_are_exact(
    public_commit: str | None,
) -> None:
    # Given: a lowercase tree identity, an optional public commit and the exact typed maps.
    versions = current_consumed_versions()
    # When: the same validator receives only well-formed values.
    require_generation_metadata(_TREE, public_commit, versions)
    # Then: the admitted maps still render the unchanged source-owned declaration.
    assert consumed_versions_from_document(versions.document()) == versions


@pytest.mark.parametrize(
    ("spec_versions", "message"),
    [
        pytest.param([("graph", "graph_v1")], "immutable ordered pairs", id="list-of-pairs"),
        pytest.param((("graph",),), "explicit semantic identifiers", id="one-element-pair"),
        pytest.param((("graph", "graph v1"),), "explicit semantic identifiers", id="spaced-word"),
        pytest.param(
            (("graph", "graph_v2"), ("dtype", "dtype_v1")),
            "ordered and unique",
            id="unsorted-meanings",
        ),
        pytest.param(
            (("graph", "graph_v1"), ("graph", "graph_v2")),
            "ordered and unique",
            id="duplicated-meaning",
        ),
    ],
)
def test_should_refuse_version_pairs_when_their_grammar_or_order_is_invalid(
    spec_versions: object, message: str
) -> None:
    # Given: valid file-format and protocol maps beside one malformed specification map.
    current = current_consumed_versions()
    # When: the immutable record validates every category at construction.
    # Then: mutable, incomplete, spaced, unsorted or duplicated meanings never form a record.
    with pytest.raises(CanonicalReferenceError, match=message):
        ConsumedVersions(
            spec_versions=cast(_VersionPairs, spec_versions),
            file_format_versions=current.file_format_versions,
            protocol_versions=current.protocol_versions,
        )


@pytest.mark.parametrize(
    ("state", "message"),
    [
        pytest.param("missing", "declaration is missing", id="missing-declaration"),
        pytest.param("symlink", "declaration is missing", id="symlinked-declaration"),
        pytest.param("invalid-utf8", "declaration is invalid", id="invalid-utf8-declaration"),
        pytest.param("invalid-json", "declaration is invalid", id="invalid-json-declaration"),
        pytest.param("indented", "is not canonical", id="non-canonical-declaration"),
    ],
)
def test_should_refuse_the_declaration_when_its_file_is_not_canonical_regular_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, message: str
) -> None:
    # Given: a stand-in module folder whose adjacent declaration is absent, linked or malformed.
    payload = Path(versions_module.__file__).with_name("consumed-versions.json").read_bytes()
    module_file = tmp_path / "canonical-reference/src/kamerton_canonical/configuration/module.py"
    module_file.parent.mkdir(parents=True)
    declaration = module_file.with_name("consumed-versions.json")
    if state == "symlink":
        target = tmp_path / "elsewhere.json"
        target.write_bytes(payload)
        declaration.symlink_to(target)
    elif state == "invalid-utf8":
        declaration.write_bytes(b"\xff\xfe")
    elif state == "invalid-json":
        declaration.write_bytes(b"{not-json")
    elif state == "indented":
        declaration.write_text(json.dumps(json.loads(payload), indent=1), encoding="utf-8")
    monkeypatch.setattr(versions_module, "__file__", str(module_file))
    # When: the adjacent declaration is read from that module directory.
    # Then: only the canonical regular file beside the module can supply consumed meanings.
    with pytest.raises(CanonicalReferenceError, match=message):
        current_consumed_versions()


def test_should_refuse_record_versions_when_the_shared_declaration_lacks_a_meaning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a well-formed declaration that omits the graph meaning every record consumes.
    current = current_consumed_versions()
    incomplete = ConsumedVersions(
        spec_versions=tuple(pair for pair in current.spec_versions if pair[0] != "graph"),
        file_format_versions=current.file_format_versions,
        protocol_versions=current.protocol_versions,
    )
    monkeypatch.setattr(versions_module, "current_consumed_versions", lambda: incomplete)
    # When: the uniform initialization-record roster is projected from that declaration.
    # Then: a missing meaning is a typed refusal, never a raw lookup failure.
    with pytest.raises(CanonicalReferenceError, match="declaration is incomplete"):
        initialization_record_versions()


def test_should_refuse_a_snapshot_when_an_exact_record_type_lacks_its_maps() -> None:
    # Given: an instance of the exact record type whose slots were never assigned.
    hollow = object.__new__(ConsumedVersions)
    # When: an immutable record's semantic roster is revalidated before admission.
    # Then: the missing maps are refused instead of escaping as an attribute error.
    with pytest.raises(CanonicalReferenceError, match="version maps are incomplete"):
        snapshot_record_versions(hollow, current_consumed_versions())


def test_should_admit_consumed_versions_when_the_document_is_exactly_the_expected_map() -> None:
    # Given: the exact projection of the current source-owned declaration.
    expected = current_consumed_versions()
    document = expected.document()
    # When: the compatibility boundary compares the complete consumed map.
    require_consumed_versions(document, expected)
    # Then: the admitted document still decodes to the same immutable record.
    assert consumed_versions_from_document(document) == expected
