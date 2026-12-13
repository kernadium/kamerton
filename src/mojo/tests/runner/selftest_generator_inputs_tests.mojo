"""Current generation/input admission over authored, device-free schema fixtures.

These are not generated selftest resources or numerical qualification. Runtime
payload integrity and generator input notes are separate from source identity.
"""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.native.native_paths import _answer_directory_from_root
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _authenticate_selected_inventory_bytes,
    _SelftestFixtureArtifact,
)
from kamerton_mojo.runner.selftest.selftest_build_identity import (
    authenticate_build_owned_selftest_generation,
    authenticate_scalar_selftest_generation,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.byte_support import _bytes
from tests.runner.consumed_metadata_tests import (
    _versions,
    _core,
    _generation_fixture,
)
from tests.runner.runner_graph_snapshot_tests import _canonical, _field
from tests.runner.runner_snapshot_producer_identity_tests import _value


def _generation_refusal(fixtures: _AuthenticatedSelftestFixtures) -> String:
    try:
        authenticate_build_owned_selftest_generation(
            fixtures, _versions(), Optional(_core())
        )
    except error:
        return error.message()
    return ""


def _scalar_refusal(
    fixtures: _AuthenticatedSelftestFixtures,
    input: RunnerJsonValue,
    sha: String,
) -> String:
    try:
        authenticate_scalar_selftest_generation(
            fixtures, input, sha, Optional(_versions()), Optional(_core())
        )
    except error:
        return error.message()
    return ""


def _generation_source(
    fixtures: _AuthenticatedSelftestFixtures,
) raises -> String:
    return _canonical(_field(fixtures.manifest, "generation_identity"))


def _canonical_bytes(value: RunnerJsonValue) raises -> List[UInt8]:
    return _bytes(_canonical(value))


def _unit_digest(bytes: List[UInt8]) raises -> String:
    try:
        return _digest(bytes)
    except error:
        raise Error("authored_fixture_digest_refused:" + error.message())


def _missing_versions_shape(source: String) -> String:
    var result = source
    var core = _core()
    result = result.replace(',"spec_versions":' + core.spec_versions, "")
    result = result.replace(
        ',"file_format_versions":' + core.file_format_versions, ""
    )
    return result.replace(',"protocol_versions":' + core.protocol_versions, "")


def _inventory_bytes(generation: String) raises -> List[UInt8]:
    return _canonical_bytes(
        _value(
            '{"artifact_set_kind":"selftest_fixture_inventory","artifacts":[],"common_output_encoding":{},"common_rows":[],"contract_id":"kamerton:engine_protocol:1.0","generation_identity":'
            + generation
            + ',"retained_suite":{},"route_sources":[],"route_templates":[]}'
        )
    )


def _inventory_refusal(
    bytes: List[UInt8], count: UInt64, sha: String
) -> String:
    try:
        _ = _authenticate_selected_inventory_bytes(bytes, count, sha)
    except error:
        return error.message()
    return ""


def _set_generation(
    mut fixtures: _AuthenticatedSelftestFixtures, source: String
) raises:
    fixtures.manifest = _value('{"generation_identity":' + source + "}")


def _scalar_input(
    mut fixtures: _AuthenticatedSelftestFixtures, missing_versions: Bool = False
) raises -> RunnerJsonValue:
    var source = _generation_source(fixtures).replace(
        "canonical_golden_generator_v1",
        "canonical_scalar_conversion_kat_generator_v1",
    )
    if missing_versions:
        source = _missing_versions_shape(source)
    var input = _value('{"generation_identity":' + source + "}")
    var bytes = _canonical_bytes(input)
    var sha = _unit_digest(bytes)
    fixtures.artifacts.append(
        _SelftestFixtureArtifact(_value("{}"), sha, bytes^)
    )
    return input^


def test_should_admit_only_current_shape_when_selected_inventory_bytes_authenticate() raises:
    # Given: An authored current generation and its exact canonical inventory bytes.
    var fixtures = _generation_fixture()
    var source = _generation_source(fixtures)
    var bytes = _inventory_bytes(source)
    # When: Selection authenticates bytes, then applies the shared generation shape.
    var refusal = _inventory_refusal(
        bytes, UInt64(len(bytes)), _unit_digest(bytes)
    )
    # Then: Current selection admits; missing and unknown fields refuse without CAS access.
    assert_equal(refusal, "")
    for changed in [
        _missing_versions_shape(source),
        source.replace('"input_files":', '"unknown_input_files":'),
    ]:
        var old = _inventory_bytes(changed)
        assert_equal(
            _inventory_refusal(old, UInt64(len(old)), _unit_digest(old)),
            "incomplete_or_unknown_snapshot_json_object",
        )


def test_should_refuse_before_field_decoding_when_captured_byte_or_count_changes() raises:
    # Given: An exact authored inventory and its independent byte identity.
    var fixtures = _generation_fixture()
    var bytes = _inventory_bytes(_generation_source(fixtures))
    var count = UInt64(len(bytes))
    var sha = _unit_digest(bytes)
    # When: A byte changes, or the expected count alone changes.
    var changed = bytes.copy()
    changed[0] ^= UInt8(1)
    # Then: Both fail exact authentication before malformed JSON can be decoded.
    assert_equal(
        _inventory_refusal(changed, count, sha),
        "selftest_fixture_identity_mismatch",
    )
    assert_equal(
        _inventory_refusal(bytes, count + 1, sha),
        "selftest_fixture_identity_mismatch",
    )


def test_should_refuse_generation_when_semantic_maps_are_absent_or_shape_is_unknown() raises:
    # Given: Missing-version and unknown-field mutations of the current record.
    var fixtures = _generation_fixture()
    var source = _generation_source(fixtures)
    # When: Both reach the same production generation authenticator used by MAX.
    # Then: Neither mutation can bypass current admission.
    for changed in [
        _missing_versions_shape(source),
        source.replace('"input_files":', '"unknown_input_files":'),
    ]:
        _set_generation(fixtures, changed)
        assert_equal(
            _generation_refusal(fixtures),
            "incomplete_or_unknown_snapshot_json_object",
        )


def test_should_project_required_meanings_when_current_generation_metadata_is_changed() raises:
    # Given: Current records with valid, missing, unknown, used and unused meanings.
    var fixtures = _generation_fixture()
    var source = _generation_source(fixtures)
    var changes: List[String] = [
        source,
        source.replace('"graph":"unit_graph_v1"', ""),
        source.replace("diagnostic_capture", "unknown_meaning"),
        source.replace("unit_graph_v1", "unit_graph_v2"),
        source.replace("unit_diagnostic_v1", "unit_diagnostic_changed_v1"),
    ]
    var expected: List[String] = [
        "",
        "missing_snapshot_json_field:graph",
        "unknown_generation_semantic_meaning",
        "generation_consumed_semantic_version_mismatch",
        "",
    ]
    # When: The unchanged shared consumed-version projection authenticates each record.
    # Then: Only current required meanings and opaque known-unused changes admit.
    for index in range(len(changes)):
        _set_generation(fixtures, changes[index])
        var before = _canonical(fixtures.manifest)
        var refusal = _generation_refusal(fixtures)
        assert_equal(refusal, expected[index])
        assert_equal(_canonical(fixtures.manifest), before)


def test_should_validate_input_files_when_generator_notes_are_malformed() raises:
    # Given: Independent non-array, empty, unsafe, duplicated and reordered input notes.
    var fixtures = _generation_fixture()
    var source = _generation_source(fixtures)
    var original = '["canonical-reference/runner.py"]'
    var changes: List[String] = [
        source.replace(original, '"canonical-reference/runner.py"'),
        source.replace(original, "[]"),
        source.replace("canonical-reference/runner.py", "../outside.py"),
        source.replace(
            original,
            '["canonical-reference/runner.py","canonical-reference/runner.py"]',
        ),
        source.replace(
            original,
            '["spec/assets/inputs.json","canonical-reference/runner.py"]',
        ),
    ]
    var expected: List[String] = [
        "invalid_snapshot_json_array",
        (
            "selftest_generation_inputs_empty: the fixture generation record"
            " declares no consumed inputs. Regenerate the selftest inventory"
            " through the governed generator with its complete current"
            " input_files list; do not patch checksums or add compatibility"
            " fields. This input-declaration invariant is non-waivable; repair"
            " the generator declarations and regenerate before retrying."
        ),
        (
            "selftest_generation_inputs_not_canonical_unique_ordered:"
            " input_files must contain unique, sorted repository-relative paths"
            " without traversal. Correct the generator input declarations and"
            " regenerate the selftest inventory through the governed generator;"
            " do not hand-edit the generated record. This input-path invariant"
            " is non-waivable; repair the declarations rather than bypassing"
            " validation."
        ),
        (
            "selftest_generation_inputs_not_canonical_unique_ordered:"
            " input_files must contain unique, sorted repository-relative paths"
            " without traversal. Correct the generator input declarations and"
            " regenerate the selftest inventory through the governed generator;"
            " do not hand-edit the generated record. This input-path invariant"
            " is non-waivable; repair the declarations rather than bypassing"
            " validation."
        ),
        (
            "selftest_generation_inputs_not_canonical_unique_ordered:"
            " input_files must contain unique, sorted repository-relative paths"
            " without traversal. Correct the generator input declarations and"
            " regenerate the selftest inventory through the governed generator;"
            " do not hand-edit the generated record. This input-path invariant"
            " is non-waivable; repair the declarations rather than bypassing"
            " validation."
        ),
    ]
    # When: Each reaches current generation input authentication.
    # Then: Its exact structural or canonical-path refusal remains enforced.
    for index in range(len(changes)):
        _set_generation(fixtures, changes[index])
        assert_equal(_generation_refusal(fixtures), expected[index])


def test_should_refuse_generator_identity_when_identifier_or_numerical_contract_changes() raises:
    # Given: Current metadata with independently changed generator and numerical identifiers.
    var fixtures = _generation_fixture()
    var source = _generation_source(fixtures)
    var changes: List[String] = [
        source,
        source.replace("canonical_golden_generator_v1", "unknown_generator"),
        source.replace(
            "canonical_r32_pinned_numpy_2_5_5_v1", "unknown_numerics"
        ),
    ]
    var invalid = String("selftest_build_generation_identity_invalid")
    var expected: List[String] = [
        "",
        invalid,
        invalid,
    ]
    # When: Both fields reach current generation admission.
    # Then: Only the selected generator and numerical contract admit, without Git pins.
    for index in range(len(changes)):
        _set_generation(fixtures, changes[index])
        assert_equal(_generation_refusal(fixtures), expected[index])


def test_should_authenticate_current_scalar_when_exact_input_is_in_captured_inventory() raises:
    # Given: Authored scalar generation metadata and its exact captured input bytes.
    var fixtures = _generation_fixture()
    var input = _scalar_input(fixtures)
    var before = _canonical_bytes(input)
    var sha = _unit_digest(before)
    # When: Scalar admission checks input identity and the same current semantic projection.
    var refusal = _scalar_refusal(fixtures, input, sha)
    # Then: It admits without rewriting provenance or synthesizing compatibility maps.
    assert_equal(refusal, "")
    assert_equal(_canonical_bytes(input), before)


def test_should_refuse_scalar_when_semantic_maps_are_missing_from_captured_input() raises:
    # Given: Scalar metadata missing semantic maps, with its exact captured byte identity.
    var fixtures = _generation_fixture()
    var input = _scalar_input(fixtures, True)
    var sha = _unit_digest(_canonical_bytes(input))
    # When: It reaches ordinary scalar generation admission.
    var refusal = _scalar_refusal(fixtures, input, sha)
    # Then: Exact payload authentication does not supply missing semantic maps.
    assert_equal(refusal, "incomplete_or_unknown_snapshot_json_object")


def test_should_refuse_scalar_payload_when_content_or_catalog_identity_changes() raises:
    # Given: Current metadata captured under an exact input digest.
    var fixtures = _generation_fixture()
    var input = _scalar_input(fixtures)
    var source = _canonical(input)
    var sha = _unit_digest(_canonical_bytes(input))
    # When: Payload bytes change, its digest is uncatalogued, or captured length changes.
    var changed = _value(source.replace("unit_graph_v1", "unit_graph_v2"))
    var altered = _scalar_refusal(fixtures, changed, sha)
    var missing = _scalar_refusal(fixtures, input, String("f") * 64)
    fixtures.artifacts[1].bytes.append(UInt8(32))
    var wrong_count = _scalar_refusal(fixtures, input, sha)
    # Then: None can reach a successful scalar generation admission.
    assert_equal(altered, "selftest_fixture_identity_mismatch")
    assert_equal(missing, "selftest_fixture_not_in_authenticated_inventory")
    assert_equal(wrong_count, "selftest_fixture_identity_mismatch")


def test_should_keep_logical_paths_when_answer_placement_is_validated() raises:
    # Given: Two current data stores and one absolute physical root.
    # When: The answer placement is validated against logical identities.
    # Then: Relocation does not rewrite either logical identity or source registry location.
    for logical in [
        "docs/evidence/goldens/v1",
        "docs/evidence/goldens/tolerance-calibration",
    ]:
        var selected: String
        try:
            selected = _answer_directory_from_root("/answers", logical)
        except failure:
            raise Error(failure.message())
        assert_equal(selected, "/answers/" + logical)
    for invalid_root in ["", "relative", "/answers/../elsewhere"]:
        var refused = False
        try:
            _ = _answer_directory_from_root(
                invalid_root, "docs/evidence/goldens/v1"
            )
        except _:
            refused = True
        assert_equal(refused, True)
    for foreign in [
        "docs/evidence/tolerance/retained-answer",
        "spec/assets/tolerance/calibration.json",
        "../outside",
    ]:
        var refused = False
        try:
            _ = _answer_directory_from_root("/answers", foreign)
        except _:
            refused = True
        assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
