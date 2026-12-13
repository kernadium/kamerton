"""Honest branch coverage for the smoke parser, runner, and verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_smoke.diagnostic import (
    RULE_DIAGNOSTIC_FIELDS,
    RULE_DIAGNOSTIC_PUBLISHABLE,
    RULE_ENVIRONMENT_IDENTITY,
    RULE_INVOCATION_IDENTITY,
    RULE_OUTPUT_IDENTITY,
    diagnostic_bytes,
)
from kamerton_smoke.envelope import (
    RULE_ARGV_LITERAL,
    RULE_ENVELOPE_FIELDS,
    RULE_ENVELOPE_JSON,
    RULE_FILE_BYTE_COUNT,
    RULE_FILE_PATH,
    RULE_FILE_RECORDS,
    RULE_FILE_SHA256,
    RULE_OUTPUT_BOUND,
    RULE_PUBLISHABLE_FALSE,
    RULE_TIMEOUT_BOUND,
    RULE_WORKING_DIRECTORY,
    JsonObject,
    JsonValue,
    SmokeFailure,
    load_envelope,
    parse_envelope_bytes,
    resolve_working_directory,
)
from kamerton_smoke.process import (
    RULE_CHILD_EXIT,
    RULE_CHILD_LAUNCH,
    RULE_CHILD_TIMEOUT,
    RULE_OUTPUT_COMPLETE,
)
from kamerton_smoke.runner import run_smoke
from kamerton_smoke.verifier import (
    RULE_COMPARISON_NONEMPTY,
    RULE_FILE_REGULAR,
    RULE_FILE_SET,
    verify_smoke,
)

_FINAL_ROOT = Path(__file__).resolve().parents[4]
_FIXTURES = _FINAL_ROOT / "tests/conformance/bootstrap/fixtures"
_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _envelope_bytes(**updates: JsonValue) -> bytes:
    document: JsonObject = {
        "argv": ["python"],
        "files": [{"byte_count": 0, "path": "artifact.txt", "sha256": _EMPTY_SHA256}],
        "maximum_output_bytes": 100,
        "publishable": False,
        "timeout_milliseconds": 1000,
        "working_directory": "work",
    }
    document.update(updates)
    return json.dumps(document, allow_nan=False, separators=(",", ":")).encode()


_ENVELOPE_FAILURES: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf" + _envelope_bytes(), RULE_ENVELOPE_JSON),
    (b"[]", RULE_ENVELOPE_FIELDS),
    (_envelope_bytes(publishable=0), RULE_PUBLISHABLE_FALSE),
    (_envelope_bytes(argv=[]), RULE_ARGV_LITERAL),
    (_envelope_bytes(argv=[""]), RULE_ARGV_LITERAL),
    (_envelope_bytes(working_directory=1), RULE_WORKING_DIRECTORY),
    (_envelope_bytes(working_directory=""), RULE_WORKING_DIRECTORY),
    (_envelope_bytes(timeout_milliseconds=60_001), RULE_TIMEOUT_BOUND),
    (_envelope_bytes(maximum_output_bytes=0), RULE_OUTPUT_BOUND),
    (_envelope_bytes(files=[]), RULE_FILE_RECORDS),
    (_envelope_bytes(files=[1]), RULE_FILE_RECORDS),
    (
        _envelope_bytes(
            files=[
                {
                    "byte_count": 0,
                    "extra": "forbidden",
                    "path": "artifact.txt",
                    "sha256": _EMPTY_SHA256,
                }
            ]
        ),
        RULE_FILE_RECORDS,
    ),
    (
        _envelope_bytes(files=[{"byte_count": 0, "path": 1, "sha256": _EMPTY_SHA256}]),
        RULE_FILE_PATH,
    ),
    (
        _envelope_bytes(files=[{"byte_count": 0, "path": "bad\\path", "sha256": _EMPTY_SHA256}]),
        RULE_FILE_PATH,
    ),
    (
        _envelope_bytes(files=[{"byte_count": 0, "path": "/absolute", "sha256": _EMPTY_SHA256}]),
        RULE_FILE_PATH,
    ),
    (
        _envelope_bytes(files=[{"byte_count": 0, "path": ".", "sha256": _EMPTY_SHA256}]),
        RULE_FILE_PATH,
    ),
    (
        _envelope_bytes(
            files=[{"byte_count": True, "path": "artifact.txt", "sha256": _EMPTY_SHA256}]
        ),
        RULE_FILE_BYTE_COUNT,
    ),
    (
        _envelope_bytes(
            files=[{"byte_count": 0, "path": "artifact.txt", "sha256": _EMPTY_SHA256.upper()}]
        ),
        RULE_FILE_SHA256,
    ),
    (
        _envelope_bytes(
            files=[
                {"byte_count": 0, "path": "z.txt", "sha256": _EMPTY_SHA256},
                {"byte_count": 0, "path": "a.txt", "sha256": _EMPTY_SHA256},
            ]
        ),
        RULE_FILE_RECORDS,
    ),
    (_envelope_bytes(unknown="forbidden"), RULE_ENVELOPE_FIELDS),
    (
        _envelope_bytes().replace(b'"timeout_milliseconds":1000', b'"timeout_milliseconds":NaN'),
        RULE_ENVELOPE_JSON,
    ),
    (
        _envelope_bytes().replace(b'"timeout_milliseconds":1000', b'"timeout_milliseconds":1e9999'),
        RULE_ENVELOPE_JSON,
    ),
    (b"\xff", RULE_ENVELOPE_JSON),
)


type DiagnosticMutation = tuple[tuple[str, ...], JsonValue, str]
_DIAGNOSTIC_FAILURES: tuple[DiagnosticMutation, ...] = (
    (("publishable",), True, RULE_DIAGNOSTIC_PUBLISHABLE),
    (("envelope", "byte_count"), 0, RULE_INVOCATION_IDENTITY),
    (("envelope", "sha256"), "0" * 64, RULE_INVOCATION_IDENTITY),
    (("invocation", "argv"), "python", RULE_INVOCATION_IDENTITY),
    (("invocation", "argv"), [1], RULE_INVOCATION_IDENTITY),
    (("invocation", "argv"), ["different"], RULE_INVOCATION_IDENTITY),
    (("invocation", "argv_sha256"), "0" * 64, RULE_INVOCATION_IDENTITY),
    (("invocation", "working_directory"), "other", RULE_INVOCATION_IDENTITY),
    (("invocation", "environment"), [], RULE_ENVIRONMENT_IDENTITY),
    (("invocation", "environment"), {"LANG": 1}, RULE_ENVIRONMENT_IDENTITY),
    (("invocation", "environment"), {}, RULE_ENVIRONMENT_IDENTITY),
    (("invocation", "environment_sha256"), "0" * 64, RULE_ENVIRONMENT_IDENTITY),
    (("process", "launch_error"), 1, RULE_DIAGNOSTIC_FIELDS),
    (("process", "launch_error"), "OSError: refused", RULE_CHILD_LAUNCH),
    (("process", "process_id"), 0, RULE_DIAGNOSTIC_FIELDS),
    (("process", "timed_out"), "false", RULE_DIAGNOSTIC_FIELDS),
    (("process", "timed_out"), True, RULE_CHILD_TIMEOUT),
    (("process", "exit_code"), True, RULE_DIAGNOSTIC_FIELDS),
    (("process", "exit_code"), 7, RULE_CHILD_EXIT),
    (("process", "termination_stage"), "kill", RULE_CHILD_EXIT),
    (("process", "monotonic_duration_nanoseconds"), 0, RULE_DIAGNOSTIC_FIELDS),
    (("process", "output_complete"), False, RULE_OUTPUT_COMPLETE),
    (("process", "stdout"), [], RULE_DIAGNOSTIC_FIELDS),
    (("process", "stdout", "retained_path"), "!", RULE_OUTPUT_IDENTITY),
    (("process", "stdout", "retained_sha256"), "0" * 64, RULE_OUTPUT_IDENTITY),
    (("process", "stdout", "retained_byte_count"), 10_000, RULE_OUTPUT_IDENTITY),
    (("process", "stdout", "truncated"), True, RULE_OUTPUT_COMPLETE),
    (("process", "stdout", "total_byte_count"), 10_000, RULE_OUTPUT_COMPLETE),
    (("process", "stdout", "sha256"), "0" * 64, RULE_OUTPUT_IDENTITY),
    (("process", "stdout", "decoded_text"), "tampered", RULE_OUTPUT_IDENTITY),
    (("files",), "not-an-array", RULE_DIAGNOSTIC_FIELDS),
    (("files",), [1], RULE_DIAGNOSTIC_FIELDS),
    (("inventory_issues",), "not-an-array", RULE_DIAGNOSTIC_FIELDS),
    (("inventory_issues",), [1], RULE_DIAGNOSTIC_FIELDS),
)


def _materialize(tmp_path: Path, fixture_name: str = "positive") -> tuple[Path, Path]:
    (tmp_path / "work").mkdir()
    envelope = tmp_path / "envelope.json"
    envelope.write_bytes((_FIXTURES / fixture_name / "envelope.json").read_bytes())
    return envelope, tmp_path / "diagnostic.json"


def _valid_diagnostic(tmp_path: Path) -> tuple[Path, Path, JsonObject]:
    envelope, diagnostic = _materialize(tmp_path)
    run_smoke(tmp_path, envelope, diagnostic)
    document = cast(JsonObject, json.loads(diagnostic.read_text(encoding="utf-8")))
    return envelope, diagnostic, document


def _replace(document: JsonObject, path: tuple[str, ...], replacement: JsonValue) -> None:
    parent = document
    for name in path[:-1]:
        parent = cast(JsonObject, parent[name])
    parent[path[-1]] = replacement


def _write_document(path: Path, document: JsonObject) -> None:
    path.write_bytes(diagnostic_bytes(document))


def _observed_file(path: Path) -> JsonObject:
    serialized = path.read_bytes()
    return {
        "byte_count": len(serialized),
        "path": path.name,
        "sha256": hashlib.sha256(serialized).hexdigest(),
    }


@pytest.mark.parametrize(
    ("serialized", "expected_rule"),
    _ENVELOPE_FAILURES,
    ids=[
        "utf8-bom",
        "non-object",
        "publishable-number",
        "empty-argv",
        "empty-argv-entry",
        "working-directory-type",
        "working-directory-empty",
        "timeout-upper-bound",
        "output-lower-bound",
        "empty-files",
        "file-record-type",
        "file-record-fields",
        "file-path-type",
        "file-path-backslash",
        "file-path-absolute",
        "file-path-dot",
        "file-byte-count-boolean",
        "file-sha-uppercase",
        "file-order",
        "unknown-envelope-field",
        "nan-token",
        "infinite-float",
        "invalid-utf8",
    ],
)
def test_should_reject_exact_rule_when_envelope_edge_is_invalid(
    serialized: bytes,
    expected_rule: str,
) -> None:
    # Given: one deliberately malformed edge of the handwritten envelope.
    # When: strict parsing evaluates the complete byte string.
    with pytest.raises(SmokeFailure) as caught:
        parse_envelope_bytes(serialized)
    # Then: the adjacent field rule, rather than a permissive coercion, fires.
    assert caught.value.rule_id == expected_rule


def test_should_accept_repository_root_when_working_directory_is_dot(tmp_path: Path) -> None:
    # Given: the sole normalized relative spelling that names the repository root.
    envelope = parse_envelope_bytes(_envelope_bytes(working_directory="."))
    # When: physical containment resolves the dot spelling.
    resolved = resolve_working_directory(tmp_path, envelope.working_directory)
    # Then: the existing real root is returned without a traversal.
    assert resolved == tmp_path.resolve()


@pytest.mark.parametrize(
    "case_name",
    ["missing-root", "missing-directory", "file-instead-of-directory"],
    ids=["missing-root", "missing-directory", "file-instead-of-directory"],
)
def test_should_reject_working_directory_when_physical_path_is_invalid(
    tmp_path: Path,
    case_name: str,
) -> None:
    # Given: a missing root, missing child, or regular file at the requested directory path.
    root = tmp_path
    relative = "work"
    if case_name == "missing-root":
        root = tmp_path / "missing-root"
        relative = "."
    elif case_name == "file-instead-of-directory":
        (tmp_path / relative).write_text("not a directory", encoding="utf-8")
    # When: strict physical containment is evaluated.
    with pytest.raises(SmokeFailure) as caught:
        resolve_working_directory(root, relative)
    # Then: every unavailable physical path uses the working-directory rule.
    assert caught.value.rule_id == RULE_WORKING_DIRECTORY


def test_should_reject_envelope_read_when_source_path_is_missing(tmp_path: Path) -> None:
    # Given: an envelope path with no retrievable bytes.
    missing = tmp_path / "missing.json"
    # When: the byte-binding loader attempts the read.
    with pytest.raises(SmokeFailure) as caught:
        load_envelope(missing)
    # Then: unreadable input is classified as strict envelope JSON failure.
    assert caught.value.rule_id == RULE_ENVELOPE_JSON


@pytest.mark.parametrize(
    ("path", "replacement", "expected_rule"),
    _DIAGNOSTIC_FAILURES,
    ids=[
        "publishable",
        "envelope-byte-count",
        "envelope-sha",
        "argv-container",
        "argv-item",
        "argv-value",
        "argv-sha",
        "working-directory",
        "environment-container",
        "environment-item",
        "environment-value",
        "environment-sha",
        "launch-error-type",
        "launch-error",
        "process-id",
        "timeout-type",
        "timeout",
        "exit-type",
        "exit-value",
        "termination-stage",
        "duration",
        "output-complete",
        "stream-container",
        "stream-retained-path",
        "stream-retained-sha",
        "stream-retained-bound",
        "stream-truncated",
        "stream-total",
        "stream-sha",
        "stream-text",
        "files-container",
        "file-container",
        "inventory-container",
        "inventory-item",
    ],
)
def test_should_reject_exact_rule_when_diagnostic_semantics_are_tampered(
    tmp_path: Path,
    path: tuple[str, ...],
    replacement: JsonValue,
    expected_rule: str,
) -> None:
    # Given: a valid real-child diagnostic with one semantic leaf altered.
    envelope, diagnostic, document = _valid_diagnostic(tmp_path)
    _replace(document, path, replacement)
    _write_document(diagnostic, document)
    # When: the independent verifier reconstructs identities and bounded output.
    with pytest.raises(SmokeFailure) as caught:
        verify_smoke(tmp_path, envelope, diagnostic)
    # Then: the exact refusal rule identifies the altered semantic boundary.
    assert caught.value.rule_id == expected_rule


@pytest.mark.parametrize(
    ("case_name", "expected_rule"),
    [
        ("empty", RULE_COMPARISON_NONEMPTY),
        ("renamed", RULE_FILE_SET),
        ("longer", RULE_FILE_BYTE_COUNT),
        ("same-length", RULE_FILE_SHA256),
        ("symlink", RULE_FILE_REGULAR),
    ],
    ids=["empty", "renamed", "longer", "same-length", "symlink"],
)
def test_should_reject_exact_rule_when_independent_file_inventory_drifts(
    tmp_path: Path,
    case_name: str,
    expected_rule: str,
) -> None:
    # Given: valid retained bytes followed by one independently observable filesystem drift.
    envelope, diagnostic, document = _valid_diagnostic(tmp_path)
    artifact = tmp_path / "work/artifact.txt"
    if case_name == "empty":
        artifact.unlink()
        document["files"] = []
    elif case_name == "renamed":
        artifact = artifact.rename(artifact.with_name("other.txt"))
        document["files"] = [_observed_file(artifact)]
    elif case_name == "longer":
        artifact.write_bytes(b"smoke-ok-extra\n")
        document["files"] = [_observed_file(artifact)]
    elif case_name == "same-length":
        artifact.write_bytes(b"smoke-NO\n")
        document["files"] = [_observed_file(artifact)]
    else:
        artifact.unlink()
        (artifact.parent / "target.txt").write_text("target", encoding="utf-8")
        artifact.symlink_to("target.txt")
    _write_document(diagnostic, document)
    # When: the verifier rescans rather than trusting the diagnostic inventory.
    with pytest.raises(SmokeFailure) as caught:
        verify_smoke(tmp_path, envelope, diagnostic)
    # Then: nonempty, set, byte, digest, and regularity failures remain distinct.
    assert caught.value.rule_id == expected_rule
