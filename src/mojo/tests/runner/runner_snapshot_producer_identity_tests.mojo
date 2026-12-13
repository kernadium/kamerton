"""Current inline producer codec fixtures are shape evidence, never build/source attestation."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.byte_support import _bytes


def _fixture_executable_sha256() -> String:
    # The fixture's single build artifact digest; a schema literal, not a real binary.
    return String("1") * 64


def _fixture() -> String:
    # These deliberately labelled schema fixtures make no real producer/source/binary claim.
    return (
        '{"build_artifacts":{"absence_reason":null,"files":[{"path":"schema-fixture-engine","sha256":"'
        + _fixture_executable_sha256()
        + '"}]},"dependency_locks":{"absence_reason":null,"files":[{"path":"schema-fixture.lock","sha256":"'
        + String("2") * 64
        + '"}]},"implementation":{"engine_id":null,"family_id":"mojo","projection_id":"mojo","registered":false},"source":{"commit":"'
        + String("3") * 40
        + '","roots":["schema-fixture/source"],"tree":"'
        + String("4") * 40
        + '"},"toolchain":[{"name":"schema-fixture-compiler","version":"schema-fixture-version"}]}'
    )


def _value(source: String) raises -> RunnerJsonValue:
    try:
        var parser = _JsonParser(_bytes(source))
        return RunnerJsonValue(parser.parse())
    except _:
        raise Error("invalid_producer_codec_fixture")


def _refused(source: String) raises -> Bool:
    var value = _value(source)
    try:
        _ = admit_mojo_snapshot_producer(value)
    except _:
        return True
    return False


def test_should_preserve_closed_candidate_identity_when_migration_scope_is_unregistered() raises:
    # Given: One exact closed schema fixture naming the declared mojo unregistered migration scope.
    var source = _fixture()
    var value = _value(source)
    var actual: List[UInt8]
    # When: The inline object is structurally admitted, without fabricating evidence or catalog entries.
    try:
        actual = admit_mojo_snapshot_producer(value).bytes()
    except _:
        raise Error("unexpected_producer_codec_refusal")
    # Then: Exact canonical object survives; engine_id stays null and registered stays false.
    assert_equal(String(from_utf8=actual), source)


def test_should_reject_when_catalog_claims_or_foreign_projection_lack_authority() raises:
    # Given: Adjacent registered, named-engine and foreign-family/projection mutations.
    var source = _fixture()
    # When: The current candidate-only implementation object is decoded.
    # Then: No schema reader can invent an active registration or restore a different family.
    assert_equal(
        _refused(source.replace('"registered":false', '"registered":true')),
        True,
    )
    assert_equal(
        _refused(source.replace('"engine_id":null', '"engine_id":"mojo"')), True
    )
    assert_equal(
        _refused(
            source.replace(
                '"family_id":"mojo"', '"family_id":"rust_educational"'
            )
        ),
        True,
    )
    assert_equal(
        _refused(
            source.replace('"projection_id":"mojo"', '"projection_id":"rust"')
        ),
        True,
    )


def test_should_preserve_shape_without_attestation_when_schema_fixture_is_consistently_registered() raises:
    # Given: A consistently registered schema fixture, not an active catalog membership.
    # Schema fixture only. The actual factory still requires compiled catalog
    # membership; accepting these bytes neither installs nor selects mojo.
    var source = (
        _fixture()
        .replace('"engine_id":null', '"engine_id":"mojo"')
        .replace('"registered":false', '"registered":true')
    )
    var value = _value(source)
    var actual: List[UInt8]
    # When: The closed producer decoder admits the internally consistent fixture bytes.
    try:
        actual = admit_mojo_snapshot_producer(value).bytes()
    except _:
        raise Error("unexpected_consistent_registered_shape_refusal")
    # Then: Its shape round-trips exactly and the inconsistent foreign engine is refused.
    assert_equal(String(from_utf8=actual), source)
    assert_equal(
        _refused(source.replace('"engine_id":"mojo"', '"engine_id":"cpp"')),
        True,
    )


def test_should_reject_when_compiled_artifact_or_absence_reason_is_inconsistent() raises:
    # Given: A missing native binary, a reason alongside actual files, and empty lock facts with no reason.
    var source = _fixture()
    var missing_binary = source.replace(
        '"build_artifacts":{"absence_reason":null,"files":[{"path":"schema-fixture-engine","sha256":"'
        + String("1") * 64
        + '"}]}',
        '"build_artifacts":{"absence_reason":"not built","files":[]}',
    )
    var absent_lock = source.replace(
        '"dependency_locks":{"absence_reason":null,"files":[{"path":"schema-fixture.lock","sha256":"'
        + String("2") * 64
        + '"}]}',
        '"dependency_locks":{"absence_reason":null,"files":[]}',
    )
    # When: The native codec reads the complete file-identity objects.
    # Then: Neither missing-binary/JIT relabelling nor contradictory absence facts are accepted.
    assert_equal(_refused(missing_binary), True)
    assert_equal(_refused(absent_lock), True)
    assert_equal(
        _refused(
            source.replace(
                '"absence_reason":null', '"absence_reason":"present"'
            )
        ),
        True,
    )


def test_should_reject_when_fields_git_paths_or_roots_violate_closed_identity() raises:
    # Given: Closed-shape, immutable-Git and UTF-8 unique relative-root violations.
    var source = _fixture()
    # When: Every nested object is decoded in its canonical closed current projection.
    # Then: No arbitrary provenance field, dirty-source placeholder or ambiguous root is retained.
    assert_equal(
        _refused(
            source.replace(
                '"registered":false', '"registered":false,"waiver":true'
            )
        ),
        True,
    )
    assert_equal(
        _refused(source.replace(String("3") * 40, String("0") * 40)), True
    )
    assert_equal(
        _refused(
            source.replace(
                '"roots":["schema-fixture/source"]', '"roots":["../source"]'
            )
        ),
        True,
    )
    assert_equal(
        _refused(
            source.replace(
                '"roots":["schema-fixture/source"]',
                '"roots":["schema-fixture/source","schema-fixture/source"]',
            )
        ),
        True,
    )
    assert_equal(
        _refused(
            source.replace(
                '"version":"schema-fixture-version"', '"version":" "'
            )
        ),
        True,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
