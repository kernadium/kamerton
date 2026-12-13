"""Source-owned compatibility and exact consumed-tree controls without numerical generation."""

import json
from pathlib import Path

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol import producer_records
from kamerton_canonical.runner.protocol.artifact_identity import generation_identity_from_document
from kamerton_canonical.runner.protocol.consumed_versions import (
    consumed_versions_from_document,
    current_consumed_versions,
    require_consumed_versions,
)
from kamerton_canonical.runner.protocol.record_errors import RecordAdmissionError
from kamerton_canonical.runner.suite.generation_source import (
    GenerationSourceError,
    committed_generation_source,
    require_public_generation_source,
)
from kamerton_canonical.runner.suite.suite_authority import generation_identity_payload
from tests.protocol.protocol_request_support import _cache_report_document
from tests.protocol.test_artifact_identity_edges import _identity
from tests.suite.test_generation_source import (
    _SOURCE_PATHS,
    _git,
    _repository,
    _resolved_git_executable,
)


def test_should_roundtrip_generation_identity_when_artifact_provenance_is_retained() -> None:
    # Given: One identity carrying semantic versions and its generator input-file note.
    identity = _identity()
    # When: The actual producer projection is consumed by the closed reader.
    document = json.loads(generation_identity_payload(identity))
    restored = generation_identity_from_document(document)
    # Then: semantic meanings survive with the exact closed field set.
    assert restored == identity
    assert set(document) == {
        "canonical_numerics_id",
        "file_format_versions",
        "generator_id",
        "input_files",
        "protocol_versions",
        "spec_versions",
    }
    assert restored.input_files == identity.input_files
    assert restored.consumed_versions == identity.consumed_versions


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing", id="missing-category"),
        pytest.param("extra", id="unknown-category"),
        pytest.param("revision", id="bare-rule-revision"),
        pytest.param("digest", id="opaque-rule-digest"),
    ],
)
def test_should_refuse_versions_when_a_category_or_semantic_identifier_is_invalid(
    mutation: str,
) -> None:
    # Given: The actual source-owned declaration with one malformed structural meaning.
    document = current_consumed_versions().document()
    if mutation == "missing":
        del document["spec_versions"]
    elif mutation == "extra":
        document["unknown"] = {}
    else:
        document["spec_versions"]["graph"] = "3" if mutation == "revision" else "a" * 64
    # When: The real typed declaration reader admits the supplied metadata.
    # Then: Rule revisions and fingerprints cannot become semantic version identifiers.
    with pytest.raises(CanonicalReferenceError):
        consumed_versions_from_document(document)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("missing", id="missing-consumed-meaning"),
        pytest.param("extra", id="unknown-consumed-meaning"),
        pytest.param("different", id="different-consumed-meaning"),
    ],
)
def test_should_refuse_compatibility_when_a_well_formed_meaning_differs(mutation: str) -> None:
    # Given: The exact expected compiled meanings and a well-formed but incompatible input.
    expected = current_consumed_versions()
    document = expected.document()
    if mutation == "missing":
        del document["protocol_versions"]["engine"]
    elif mutation == "extra":
        document["protocol_versions"]["unknown"] = "unknown_protocol_v1"
    else:
        document["protocol_versions"]["engine"] = "kamerton:engine_protocol:9.0"
    # When: The compatibility boundary compares the entire consumed map.
    # Then: No missing, extra or different meaning can be silently ignored.
    with pytest.raises(CanonicalReferenceError, match="version differs"):
        require_consumed_versions(document, expected)


def test_should_refuse_fingerprint_only_snapshot_when_version_maps_are_required() -> None:
    # Given: A valid projection whose version maps are replaced by unknown digest fields.
    report = _cache_report_document()
    snapshot = report["provenance"]["snapshots"][0]
    assert snapshot["snapshot_identity"]["type"] == "activation_cache_v1"
    assert producer_records.producer_snapshots(report) == [snapshot]
    for category in current_consumed_versions().document():
        del snapshot[category]
    snapshot.update(
        unrecognized_digest_a="1" * 64,
        unrecognized_digest_b="2" * 64,
        unrecognized_digest_c="3" * 64,
    )
    # When: The actual persisted-producer reader validates its closed snapshot fields.
    # Then: unknown snapshot fields are refused without alias or implicit conversion.
    with pytest.raises(
        RecordAdmissionError, match="producer object fields are incomplete or unknown"
    ):
        producer_records.producer_snapshots(report)


def test_should_refuse_generation_when_unknown_revision_field_replaces_version_maps() -> None:
    # Given: a generation document whose version maps are replaced by an unknown field.
    document = json.loads(generation_identity_payload(_identity()))
    for category in current_consumed_versions().document():
        del document[category]
    document["unknown_revision_field"] = "1" * 40
    # When: The generation reader admits the document.
    # Then: bare revision metadata is not silently accepted in place of semantic version maps.
    with pytest.raises(CanonicalReferenceError):
        generation_identity_from_document(document)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("unconsumed", id="unconsumed-document"),
        pytest.param("bytes", id="consumed-bytes"),
        pytest.param("mode", id="consumed-executable-mode"),
    ],
)
def test_should_capture_actual_git_inputs_when_source_or_unconsumed_metadata_changes(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: A real committed input closure captured through the existing shared Git builder.
    git = _resolved_git_executable(Path(__file__).resolve().parents[3])
    root, revision = _repository(tmp_path, git)
    before = committed_generation_source(
        source_root=root, supplied_revision=revision, source_paths=_SOURCE_PATHS, git_executable=git
    )
    if mutation == "unconsumed":
        (root / "notes.md").write_bytes(b"not consumed\n")
    elif mutation == "bytes":
        (root / _SOURCE_PATHS[1]).write_bytes(b"VALUE = 2\n")
    else:
        (root / _SOURCE_PATHS[1]).chmod(0o755)
    _git(git, root, "add", "--all")
    _git(
        git,
        root,
        "-c",
        "user.name=Kamerton Tests",
        "-c",
        "user.email=tests@example.invalid",
        "commit",
        "--quiet",
        "-m",
        "changed fixture",
    )
    # When: Both sides are captured fresh from original names, modes and committed byte inputs.
    after = committed_generation_source(
        source_root=root, supplied_revision=None, source_paths=_SOURCE_PATHS, git_executable=git
    )
    # Then: Unconsumed metadata does not invalidate the tree, while bytes and modes do.
    assert after.reference_revision != before.reference_revision
    assert (after.source_tree == before.source_tree) is (mutation == "unconsumed")


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param(False, id="explicit-matching-public-snapshot"),
        pytest.param(True, id="different-public-consumed-inputs"),
    ],
)
def test_should_verify_public_source_when_a_snapshot_is_explicitly_designated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: bool,
) -> None:
    # Given: A real consumed tree and one explicitly designated fixture snapshot, not ambient HEAD.
    git = _resolved_git_executable(Path(__file__).resolve().parents[3])
    monkeypatch.setenv("PATH", str(Path(git).parent))
    root, public = _repository(tmp_path, git)
    if changed:
        (root / _SOURCE_PATHS[1]).write_bytes(b"VALUE = 3\n")
        _git(git, root, "add", "--all")
        _git(
            git,
            root,
            "-c",
            "user.name=Kamerton Tests",
            "-c",
            "user.email=tests@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "different inputs",
        )
    current = committed_generation_source(
        source_root=root, supplied_revision=None, source_paths=_SOURCE_PATHS, git_executable=git
    )
    # When: The actual source-binding helper checks only the explicit public locator.
    # Then: Matching consumed inputs pass; a mismatched snapshot refuses before generation.
    if changed:
        with pytest.raises(GenerationSourceError, match="differs from consumed generation inputs"):
            require_public_generation_source(root, public, current.source_tree, _SOURCE_PATHS)
    else:
        require_public_generation_source(root, public, current.source_tree, _SOURCE_PATHS)
