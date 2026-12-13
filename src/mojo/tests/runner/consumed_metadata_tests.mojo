"""New device-free consumed-version controls over explicit synthetic metadata.

Literal source trees and generation facts below are schema fixtures, not actual
build qualification, retained historical provenance or numerical evidence.
"""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
    require_snapshot_versions,
    require_generation_versions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.native.native_snapshot_context import (
    actual_consumed_versions,
    actual_generation_versions,
    _digest,
)
from kamerton_mojo.runner.selftest.selftest_build_identity import (
    authenticate_build_owned_selftest_generation,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _SelftestFixtureArtifact,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)
from tests.byte_support import _bytes


def _versions() -> SnapshotConsumedVersions:
    return SnapshotConsumedVersions(
        '{"graph":"unit_graph_v1"}',
        '{"activation_cache":"activation_cache_v1","tensorpack":"kamerton:tensorpack:1.0"}',
        '{"engine":"kamerton:engine_protocol:1.0"}',
    )


def _core() -> SnapshotConsumedVersions:
    return SnapshotConsumedVersions(
        '{"graph":"unit_graph_v1"}',
        '{"activation_cache":"activation_cache_v1","diagnostic_capture":"unit_diagnostic_v1","tensorpack":"kamerton:tensorpack:1.0"}',
        '{"engine":"kamerton:engine_protocol:1.0"}',
    )


def _document(diagnostic: Bool = False) -> String:
    var versions = _core() if diagnostic else _versions()
    return (
        '{"file_format_versions":'
        + versions.file_format_versions
        + ',"protocol_versions":'
        + versions.protocol_versions
        + ',"spec_versions":'
        + versions.spec_versions
        + "}"
    )


def _snapshot_refused(source: String) raises -> Bool:
    var value = _value(source)
    try:
        require_snapshot_versions(value, _versions())
    except _:
        return True
    return False


def _generation_refused(source: String) raises -> Bool:
    var value = _value(source)
    try:
        require_generation_versions(value, _versions(), _core())
    except _:
        return True
    return False


def test_should_enforce_exact_snapshot_maps_when_metadata_is_current_or_changed() raises:
    # Given: A complete current semantic declaration and independent map defects.
    # When: Each document reaches the production snapshot map validator.
    # Then: Only the exact current consumed maps are admitted.
    assert_equal(_snapshot_refused(_document()), False)
    for changed in [
        _document().replace("unit_graph_v1", "unit_graph_v2"),
        _document().replace(
            '"graph":"unit_graph_v1"', '"other":"unit_graph_v1"'
        ),
        _document().replace('"spec_versions":', '"graph_decision_sha256":'),
        _document(True),
        _document().replace("activation_cache_v1", "activation_cache_v2"),
    ]:
        assert_equal(_snapshot_refused(changed), True)


def test_should_preserve_original_bytes_when_generation_meanings_are_projected() raises:
    # Given: A generation record with a changed known but unconsumed meaning.
    var source = _document(True).replace(
        "unit_diagnostic_v1", "unit_diagnostic_original_v0"
    )
    var original = _bytes(source)
    # When: Required, unknown and used meanings are independently checked.
    # Then: The original remains unchanged and only the legitimate projection admits.
    assert_equal(_generation_refused(source), False)
    assert_equal(_bytes(source), original)
    for changed in [
        source.replace("unit_graph_v1", "unit_graph_v2"),
        source.replace(
            '"graph":"unit_graph_v1"', '"missing_graph":"unit_graph_v1"'
        ),
        source.replace("diagnostic_capture", "unknown_meaning"),
    ]:
        assert_equal(_generation_refused(changed), True)


def test_should_refuse_version_values_when_rule_digests_or_revision_numbers_are_supplied() raises:
    # Given: Digest-shaped strings and integer-like revision values.
    # When: Each replaces a required semantic version in the complete record.
    # Then: None is accepted as a version meaning.
    for value in [
        '"' + String("a") * 64 + '"',
        '"' + String("b") * 40 + '"',
        '"16"',
        "16",
    ]:
        assert_equal(
            _generation_refused(
                _document(True).replace('"unit_graph_v1"', value)
            ),
            True,
        )


def test_should_accept_null_but_refuse_arbitrary_text_when_public_commit_is_declared() raises:
    # Given: A complete producer fixture with an exact source tree.
    var source = _fixture()
    # Existing fixture identities are exact forty-byte schema values.
    var commit = '"commit":"' + String("3") * 40 + '"'
    var nullable = source.replace(commit, '"commit":null')
    # When: Null and an arbitrary non-Git string are independently admitted.
    # Then: Only the nullable public-commit declaration is valid.
    assert_equal(nullable != source, True)
    var value = _value(nullable)
    var admitted: Bool
    try:
        _ = admit_mojo_snapshot_producer(value)
        admitted = True
    except _:
        raise Error("nullable_public_commit_refused")
    assert_equal(admitted, True)
    var invalid = _value(
        nullable.replace('"commit":null', '"commit":"internal-head"')
    )
    var refused = False
    try:
        _ = admit_mojo_snapshot_producer(invalid)
    except _:
        refused = True
    assert_equal(refused, True)


def _generation_fixture(
    unknown_field: Bool = False,
    input_path: String = "canonical-reference/runner.py",
) raises -> _AuthenticatedSelftestFixtures:
    var attestation = _bytes("unit-captured-input")
    var runtime_sha: String
    try:
        runtime_sha = _digest(attestation)
    except _:
        raise Error("invalid_runtime_fixture_digest")
    var source = (
        '{"canonical_numerics_id":"canonical_r32_pinned_numpy_2_5_5_v1","generator_id":"canonical_golden_generator_v1","input_files":["'
        + input_path
        + '"]'
    )
    var core = _core()
    source += (
        ',"spec_versions":'
        + core.spec_versions
        + ',"file_format_versions":'
        + core.file_format_versions
        + ',"protocol_versions":'
        + core.protocol_versions
        + "}"
    )
    if unknown_field:
        source = source.replace(
            '"generator_id":', '"unknown":null,"generator_id":'
        )
    var manifest = _value('{"generation_identity":' + source + "}")
    var artifacts = List[_SelftestFixtureArtifact]()
    artifacts.append(
        _SelftestFixtureArtifact(_value("{}"), runtime_sha, attestation^)
    )
    return _AuthenticatedSelftestFixtures(manifest^, artifacts^)


def test_should_validate_generator_note_when_input_files_or_closed_shape_change() raises:
    # Given: Current synthetic generation records and one unknown-field mutation.
    # When: They reach the actual generation authenticator with exact semantic maps.
    # Then: Canonical input notes admit without a static source pin; unknown fields refuse.
    for input_path in [
        "canonical-reference/runner.py",
        "spec/assets/inputs.json",
    ]:
        var fixtures = _generation_fixture(input_path=input_path)
        var accepted: Bool
        try:
            authenticate_build_owned_selftest_generation(
                fixtures, _versions(), Optional(_core())
            )
            accepted = True
        except _:
            raise Error("current_generation_shape_refused")
        assert_equal(accepted, True)
    var old = _generation_fixture(True)
    var refused = False
    try:
        authenticate_build_owned_selftest_generation(
            old, _versions(), Optional(_core())
        )
    except _:
        refused = True
    assert_equal(refused, True)


def test_should_validate_semantic_projection_when_actual_metadata_is_compiled() raises:
    # Given: The metadata object linked by the existing registered build recipe.
    var own: SnapshotConsumedVersions
    var core: SnapshotConsumedVersions
    # When: The real compiled-byte adapter reads both declarations.
    try:
        own = actual_consumed_versions()
        core = actual_generation_versions()
    except _:
        raise Error("compiled_metadata_versions_refused")
    var generation = _value(
        '{"spec_versions":'
        + core.spec_versions
        + ',"file_format_versions":'
        + core.file_format_versions
        + ',"protocol_versions":'
        + core.protocol_versions
        + "}"
    )
    # Then: All compiled maps are semantic maps and the own subset matches the core.
    try:
        own.validate()
        core.validate()
        require_generation_versions(generation, own, core)
    except error:
        raise Error("compiled_metadata_projection_invalid:" + error.message())
    assert_equal(own.spec_versions != "{}", True)
    assert_equal(own.file_format_versions != "{}", True)
    assert_equal(own.protocol_versions != "{}", True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
