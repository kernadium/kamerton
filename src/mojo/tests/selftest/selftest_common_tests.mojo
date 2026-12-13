"""Focused shared-CAS authentication and actual backend-free product KAT controls."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.selftest.selftest_common import (
    _CommonSelftestResult,
    _hex_word,
    execute_common_selftests,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _authenticate_fixture_bytes,
    _authenticate_selected_inventory_bytes,
    _case_reference,
    _retained_fixture_content,
    capture_selftest_fixtures,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from tests.tensorpack.tensorpack_known_answer import (
    _tensorpack_known_answer_bytes,
)


def _capture() raises -> _AuthenticatedSelftestFixtures:
    try:
        return capture_selftest_fixtures(native_cwd())
    except error:
        raise Error("unexpected_fixture_capture_refusal:" + error.message())


def _execute(
    fixtures: _AuthenticatedSelftestFixtures,
) raises -> List[_CommonSelftestResult]:
    try:
        return execute_common_selftests(fixtures)
    except error:
        raise Error("unexpected_common_selftest_refusal:" + error.message())


def _content_refusal(
    fixtures: _AuthenticatedSelftestFixtures, sha256: String
) -> Int32:
    try:
        _ = fixtures.content(sha256)
    except error:
        return error.exit_code()
    return -1


def _inventory_refusal(
    bytes: List[UInt8], count: UInt64, sha: String
) -> String:
    try:
        _ = _authenticate_selected_inventory_bytes(bytes, count, sha)
    except error:
        return String(error.exit_code()) + ":" + error.message()
    return "not_refused"


def _artifact_refusal(
    bytes: List[UInt8], count: UInt64, sha256: String
) -> Int32:
    try:
        _authenticate_fixture_bytes(bytes, count, sha256)
    except error:
        return error.exit_code()
    return -1


def _word(value: String, digits: Int) raises -> UInt64:
    try:
        return _hex_word(value, digits)
    except error:
        raise Error("unexpected_fixture_word_refusal:" + error.message())


def _word_refusal(value: String) -> Int32:
    try:
        _ = _hex_word(value, 8)
    except error:
        return error.exit_code()
    return -1


def test_should_execute_four_selected_common_cases_when_shared_closure_authenticates() raises:
    # Given: The selected inventory and independent expected CAS objects.
    var fixtures = _capture()
    # When: Existing product paths compute all four backend-free outputs.
    var results = _execute(fixtures)
    # Then: Every complete byte sequence equals its independent retained answer.
    var names: List[String] = [
        "dtype_scalar_conversion_kat",
        "initialization_kat",
        "normal_random_numbers_kat",
        "random_permutation_kat",
    ]
    var counts: List[UInt64] = [
        UInt64(88),
        UInt64(427392),
        UInt64(16),
        UInt64(48),
    ]
    assert_equal(len(results), 4)
    for index in range(len(results)):
        assert_equal(results[index].fixture_id, names[index])
        assert_equal(
            results[index].observed_sha256, results[index].expected_sha256
        )
        assert_equal(results[index].byte_count, counts[index])
    # Missing/unretained content cannot be substituted for an expected answer.
    assert_equal(
        _content_refusal(
            fixtures,
            "0000000000000000000000000000000000000000000000000000000000000000",
        ),
        Int32(4),
    )


def test_should_refuse_before_parsing_or_computation_when_inventory_changes() raises:
    # Given: A captured inventory and its per-invocation identity before corruption.
    var fixtures = _capture()
    var bytes: List[UInt8]
    var count: UInt64
    var sha: String
    try:
        bytes = canonical(fixtures.manifest)
        count = UInt64(len(bytes))
        sha = _digest(bytes)
    except error:
        raise Error("unexpected_inventory_identity_refusal:" + error.message())
    bytes[0] = UInt8(ord("!"))
    # When: The changed inventory is presented to the build-owned reader.
    var message = _inventory_refusal(bytes, count, sha)
    # Then: Its own changed content cannot redefine the roster or expected bytes.
    assert_equal(message, "4:selftest_fixture_identity_mismatch")


def test_should_refuse_artifact_corruption_and_count_changes_when_content_is_retained() raises:
    # Given: The current independent permutation answer, selected by semantic case ID.
    var fixtures = _capture()
    var bytes: List[UInt8]
    var sha256 = String("")
    try:
        var rows = fixtures.common_rows()
        for index in range(len(rows)):
            if (
                text(field(rows[index], "fixture_id"))
                == "random_permutation_kat"
            ):
                sha256 = text(
                    field(field(rows[index], "comparison"), "expected_sha256")
                )
        bytes = fixtures.content(sha256)
    except error:
        raise Error("unexpected_permutation_fixture_refusal:" + error.message())
    assert_equal(_artifact_refusal(bytes, UInt64(48), sha256), Int32(-1))
    # When: Either exact extent or content no longer matches its selected reference.
    var wrong_count = _artifact_refusal(bytes, UInt64(49), sha256)
    bytes[0] ^= UInt8(1)
    var changed_content = _artifact_refusal(bytes, UInt64(48), sha256)
    # Then: Neither adjacent altered expected asset can reach a comparison.
    assert_equal(wrong_count, Int32(4))
    assert_equal(changed_content, Int32(4))


def test_should_preserve_full_width_words_when_encoding_is_canonical_and_refuse_other_spellings() raises:
    # Given: Retained KAT words are unsigned exact bit strings, not JSON numbers.
    assert_equal(_word("ffffffffffffffff", 16), UInt64.MAX)
    assert_equal(_word("00000000", 8), UInt64(0))
    var inputs: List[String] = [
        "FFFFFFFF",
        "0xffffffff",
        "fffffffff",
        "0000000g",
    ]
    # When: Adjacent encodings are supplied to the same current input codec.
    for input in inputs:
        var refused = _word_refusal(input)
        # Then: No alias, truncation, float mediation or compatibility spelling enters.
        assert_equal(refused, Int32(4))


def test_should_match_all_retained_wire_bytes_when_known_answer_padding_uses_native_fill() raises:
    # Given: The current authenticated case2b/fp32 logical target, not a pinned hash.
    var fixtures = _capture()
    var retained = List[UInt8]()
    var selected = 0
    try:
        var routes = array(field(fixtures.manifest, "route_sources"))
        for index in range(len(routes)):
            if (
                text(field(routes[index], "roster_id")) == "2b"
                and text(field(routes[index], "numeric_mode")) == "fp32"
            ):
                var manifest = _json_value(
                    fixtures.referenced_content(
                        field(routes[index], "manifest")
                    )
                )
                retained = _retained_fixture_content(
                    native_cwd(), _case_reference(manifest, "logical_target")
                )
                selected += 1
    except error:
        raise Error("unexpected_wire_fixture_refusal:" + error.message())
    # When: The independent header/payload literals and native padding are assembled.
    var authored = _tensorpack_known_answer_bytes()
    # Then: All144 actual bytes match the retained CAS, including every padding byte.
    assert_equal(selected, 1)
    assert_equal(len(authored), 144)
    assert_equal(len(retained), 144)
    for index in range(144):
        assert_equal(
            authored[index], retained[index], "wire byte " + String(index)
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
