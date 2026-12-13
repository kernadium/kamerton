"""Strict smoke envelope unit tests."""

from __future__ import annotations

from pathlib import Path

from kamerton_smoke.envelope import (
    ENVELOPE_RULE_IDS,
    SmokeFailure,
    parse_envelope_bytes,
    resolve_working_directory,
)

_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_EXPECTED_OUTPUT_BOUND = 100
_EXPECTED_TIMEOUT_MILLISECONDS = 1000


def _envelope(**replacements: str) -> bytes:
    values = {
        "publishable": "false",
        "argv": '["python"]',
        "working_directory": '"work"',
        "timeout_milliseconds": "1000",
        "maximum_output_bytes": "100",
        "files": ('[{"path":"artifact.txt","byte_count":0,"sha256":"' + _EMPTY_SHA256 + '"}]'),
    }
    values.update(replacements)
    return (
        "{"
        f'"publishable":{values["publishable"]},'
        f'"argv":{values["argv"]},'
        f'"working_directory":{values["working_directory"]},'
        f'"timeout_milliseconds":{values["timeout_milliseconds"]},'
        f'"maximum_output_bytes":{values["maximum_output_bytes"]},'
        f'"files":{values["files"]}'
        "}"
    ).encode()


def _caught_rule(serialized: bytes) -> str:
    try:
        parse_envelope_bytes(serialized)
    except SmokeFailure as caught_error:
        return caught_error.rule_id
    raise AssertionError("expected envelope failure")


def test_should_parse_exact_values_when_envelope_is_valid() -> None:
    # Given: one exact six-field nonpublishable envelope.
    serialized = _envelope()
    # When: the handwritten parser validates it.
    parsed = parse_envelope_bytes(serialized)
    # Then: literal invocation and bounded controls survive without a contract identity.
    assert parsed.argv == ("python",)
    assert parsed.working_directory == "work"
    assert parsed.timeout_milliseconds == _EXPECTED_TIMEOUT_MILLISECONDS
    assert parsed.maximum_output_bytes == _EXPECTED_OUTPUT_BOUND
    assert parsed.files[0].path == "artifact.txt"


def test_should_reject_duplicate_key_when_json_is_ambiguous() -> None:
    # Given: a valid envelope with a duplicate publishability key.
    serialized = _envelope().replace(b"{", b'{"publishable":false,', 1)
    # When: strict JSON parsing observes the duplicate.
    rule_id = _caught_rule(serialized)
    # Then: the stable JSON rule fires.
    assert rule_id == "SMOKE_ENVELOPE_JSON"


def test_should_reject_boolean_when_integer_bound_is_required() -> None:
    # Given: JSON true in the integer timeout field.
    serialized = _envelope(timeout_milliseconds="true")
    # When: type-strict bound validation executes.
    rule_id = _caught_rule(serialized)
    # Then: Boolean-as-integer coercion is refused.
    assert rule_id == "SMOKE_TIMEOUT_BOUND"


def test_should_reject_symlink_when_working_directory_is_not_physical(
    tmp_path: Path,
) -> None:
    # Given: a contained spelling whose only directory component is a symlink.
    real_directory = tmp_path / "real"
    real_directory.mkdir()
    (tmp_path / "work").symlink_to(real_directory, target_is_directory=True)
    # When: physical containment validation resolves the directory.
    try:
        resolve_working_directory(tmp_path, "work")
    except SmokeFailure as caught_error:
        rule_id = caught_error.rule_id
    else:
        raise AssertionError("expected working-directory failure")
    # Then: the symlink is rejected under the working-directory rule.
    assert rule_id == "SMOKE_WORKING_DIRECTORY"


def test_should_export_nonempty_unique_ids_when_checker_registry_imports_rules() -> None:
    # Given: the envelope rule export.
    rule_ids = tuple(ENVELOPE_RULE_IDS)
    # When: its cardinality and prefix are inspected.
    unique_rule_ids = set(rule_ids)
    # Then: every entry is a stable smoke-rule identity.
    assert rule_ids
    assert len(rule_ids) == len(unique_rule_ids)
    assert all(rule_id.startswith("SMOKE_") for rule_id in rule_ids)
