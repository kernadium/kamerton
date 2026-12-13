"""Pure catalog shape fixtures, never selected registration or GPU evidence."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.mojo_catalog_registration import (
    selected_mojo_catalog_membership,
)
from kamerton_mojo.runner.native.native_snapshot_context import _embedded
from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.byte_support import _bytes


def _row(engine: String, status: String = "preview") -> String:
    return (
        '{"documentation":{"build":"spec/quality-gates.json","hardware":"src/mojo/README.md","help":"src/mojo/README.md","limitations":"src/mojo/README.md","reproduction":"src/mojo/README.md","roadmap":"README.md","status":"README.md"},"engine_id":"'
        + engine
        + '","status":"'
        + status
        + '"}'
    )


def _catalog(rows: String) -> String:
    return '{"engines":[' + rows + "]}"


def _membership(value: String) raises -> Bool:
    try:
        return selected_mojo_catalog_membership(_bytes(value))
    except error:
        raise Error("unexpected_catalog_fixture:" + error.message())


def _refused(value: String) -> Bool:
    try:
        _ = selected_mojo_catalog_membership(_bytes(value))
    except _:
        return True
    return False


def _canonical_catalog_text(bytes: List[UInt8]) raises -> String:
    var value: RunnerJsonValue
    try:
        value = _json_value(bytes)
    except error:
        raise Error("catalog_fixture_parse_failed:" + error.message())
    # Typed raises: canonicalization raises RunnerRequestError and UTF-8
    # decoding raises Error, so each call gets its own handler.
    var canonical: List[UInt8]
    try:
        canonical = _canonicalize_json_value(value)
    except _:
        raise Error("catalog_fixture_canonicalization_failed")
    try:
        return String(from_utf8=canonical)
    except _:
        raise Error("catalog_fixture_canonicalization_failed")


def test_should_keep_absence_distinct_from_support_when_catalog_omits_mojo() raises:
    # Given: Current no-LF canonical empty and metadata-bearing foreign catalogs.
    # When: Membership is decoded without selecting or executing a device.
    # Then: Neither fixture admits Mojo membership or implies device capability.
    assert_equal(_membership(_catalog(_row("cpp"))), False)
    assert_equal(_membership(_catalog("")), False)


def test_should_parse_membership_without_installation_when_schema_fixture_contains_mojo() raises:
    # Given: One canonical sorted schema fixture containing cpp and mojo rows.
    # When: The private membership decoder reads the fixture bytes.
    # Then: Mojo membership is true only as decoded shape, without catalog installation.
    assert_equal(
        _membership(_catalog(_row("cpp") + "," + _row("mojo", "accepted"))),
        True,
    )


def test_should_refuse_when_catalog_rows_are_duplicate_unordered_or_extended() raises:
    # Given: Canonical-looking fixtures with duplicates, reversed order or extra row fields.
    # When: Each fixture reaches the closed catalog decoder.
    # Then: Every malformed row inventory is refused.
    assert_equal(
        _refused(_catalog(_row("mojo") + "," + _row("mojo"))),
        True,
    )
    assert_equal(_refused(_catalog(_row("mojo") + "," + _row("cpp"))), True)
    assert_equal(
        _refused(
            _catalog(_row("mojo") + ',{"engine_id":"other","registered":true}')
        ),
        True,
    )


def test_should_preserve_membership_when_source_json_formatting_changes() raises:
    # Given: Equivalent source registries with whitespace, trailing LF or reordered members.
    # When: The authenticated source decoder normalizes only its parsing view.
    # Then: Formatting does not change membership or create a registration claim.
    assert_equal(_membership('{ "engines":[]}'), False)
    assert_equal(_membership('{"engines":[]}\n'), False)
    assert_equal(_membership('{"engines":[]}\n\n'), False)
    var row = _row("mojo")
    var reordered = row.replace(
        '{"documentation":', '{"status":"preview","documentation":'
    ).replace(',"engine_id":"mojo","status":"preview"}', ',"engine_id":"mojo"}')
    assert_equal(_membership(" \n" + _catalog(reordered) + "\n"), True)


def test_should_refuse_when_catalog_shape_is_malformed_unknown_or_duplicated() raises:
    # Given: Malformed JSON and duplicate/unknown members at each closed object level.
    # When: Normalization preserves duplicates for the closed-shape cursor.
    # Then: None can be collapsed into an admitted registry.
    assert_equal(_refused('{"engines":['), True)
    assert_equal(_refused('{"engines":[],"registered":true}'), True)
    assert_equal(_refused('{"engines":[],"engines":[]}'), True)
    var row = _row("mojo")
    assert_equal(
        _refused(
            _catalog(
                row.replace(
                    '"engine_id":"mojo"',
                    '"engine_id":"mojo","engine_id":"mojo"',
                )
            )
        ),
        True,
    )
    assert_equal(
        _refused(
            _catalog(row.replace('"build":', '"build":"duplicate","build":'))
        ),
        True,
    )
    assert_equal(
        _refused(
            _catalog(row.replace('"build":', '"unknown":"extra","build":'))
        ),
        True,
    )


def test_should_preserve_actual_membership_when_current_catalog_is_embedded() raises:
    # Given: The exact current registry consumed by the native build-input object.
    # When: Membership reads those immutable source bytes, including metadata.
    # Then: Membership follows the actual row, not a hard-coded registration flag.
    var member: Bool
    var actual: List[UInt8]
    try:
        actual = _embedded(UInt32(2))
        member = selected_mojo_catalog_membership(actual)
    except error:
        raise Error("actual_current_catalog_refused:" + error.message())
    # Canonical strings escape their internal quotes, so this literal exact
    # member cannot be supplied by a documentation path or other string value.
    var expected = '"engine_id":"mojo"' in _canonical_catalog_text(actual)
    assert_equal(member, expected)


def test_should_refuse_when_catalog_encodings_are_incomplete_or_invalid() raises:
    # Given: ID-only rows, incomplete metadata and an unknown status.
    # When: The closed registry decoder reads them.
    # Then: Every incomplete row or unsupported status is refused.
    assert_equal(_refused('{"engines":[{"engine_id":"mojo"}]}'), True)
    assert_equal(_refused(_catalog(_row("mojo", "unknown"))), True)
    assert_equal(
        _refused(
            '{"engines":[{"documentation":{},"engine_id":"mojo","status":"preview"}]}'
        ),
        True,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
