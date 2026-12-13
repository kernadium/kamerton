"""Focused supplied-provider and independent expected/observed identity controls."""

from std.collections import List
from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    capture_build_owned_selftest_fixtures,
    _SELFTEST_ROOT,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    _fixture_payload,
    _graph_manifest,
    execute_graph_selftests,
)
from kamerton_mojo.runner.selftest.selftest_output_identity import (
    _SelftestOutputIdentityPair,
    capture_selftest_output_identity_pair,
    project_selftest_output_identity,
    project_selftest_output_identities,
)
from kamerton_mojo.runner.snapshot.snapshot_json import closed, field, text
from kamerton_mojo.runner.types import ArtifactReference


def _pair(
    expected: List[UInt8], observed: List[UInt8], declared: List[UInt8]
) raises OperationFailure -> _SelftestOutputIdentityPair:
    var reference = ArtifactReference(
        "normal_random_numbers",
        "kamerton:engine_protocol:1.0",
        "application/octet-stream",
        "private-answer",
        String(len(declared)),
        _digest(declared),
    )
    return capture_selftest_output_identity_pair(reference, expected, observed)


def _field(
    pair: _SelftestOutputIdentityPair, expected: Bool, name: String
) raises -> String:
    try:
        var projection = project_selftest_output_identity(pair, expected)
        closed(
            projection,
            ["name", "contract_id", "media_type", "byte_count", "sha256"],
        )
        return text(field(projection, name))
    except error:
        raise Error("unexpected_projection_refusal:" + error.message())


def _refusal(
    expected: List[UInt8], observed: List[UInt8], declared: List[UInt8]
) -> String:
    try:
        _ = _pair(expected, observed, declared)
    except error:
        return error.message()
    return "not_refused"


def _numeric_identity_facts() raises -> List[String]:
    try:
        var fixtures = capture_build_owned_selftest_fixtures(
            native_cwd(),
            String(_SELFTEST_ROOT),
        )
        var manifest = _graph_manifest(
            fixtures, field(fixtures.route_templates()[1], "row"), "fp32"
        )
        var results = execute_graph_selftests(native_cwd(), fixtures, "fp32")
        var roles: List[String] = [
            "phase01_expected_forward",
            "phase01_expected_backward",
        ]
        var pairs = List[_SelftestOutputIdentityPair]()
        for index in range(len(roles)):
            var answer = _fixture_payload(native_cwd(), manifest, roles[index])
            pairs.append(
                capture_selftest_output_identity_pair(
                    answer.reference(),
                    answer.bytes(),
                    results[index].observed_bytes,
                )
            )
        var answers = project_selftest_output_identities(pairs, True)
        var actual = project_selftest_output_identities(pairs, False)
        var facts = List[String]()
        for index in range(len(roles)):
            if (
                text(field(actual[index], "sha256"))
                != results[index].observed_sha256
                or text(field(answers[index], "sha256"))
                != results[index].expected_sha256
            ):
                raise _io("numeric_identity_not_its_collected_pack")
            facts.append(text(field(answers[index], "name")))
            facts.append(results[index].disposition)
        return facts^
    except error:
        raise Error("unexpected_numeric_identity_refusal:" + error.message())


def test_should_distinguish_expected_from_observed_when_supplied_output_payloads_differ() raises:
    # Given: An independently identified answer and a different actual payload.
    var expected: List[UInt8] = [1, 2]
    var observed: List[UInt8] = [1, 3, 4]
    var pair: _SelftestOutputIdentityPair
    try:
        pair = _pair(expected, observed, expected)
    except error:
        raise Error("unexpected_pair_capture_refusal:" + error.message())
    # When: The existing five-field content-identity projection is applied separately.
    var answer_name = _field(pair, True, "name")
    var actual_name = _field(pair, False, "name")
    # Then: Names/contracts stay exact, paths disappear and digest/count facts differ.
    assert_equal(answer_name, String("normal_random_numbers"))
    assert_equal(actual_name, answer_name)
    assert_equal(_field(pair, True, "byte_count"), String("2"))
    assert_equal(_field(pair, False, "byte_count"), String("3"))
    assert_equal(
        _field(pair, True, "sha256") == _field(pair, False, "sha256"), False
    )
    assert_equal(pair.expected_bytes, expected)
    assert_equal(pair.observed_bytes, observed)


def test_should_refuse_invented_expectation_or_empty_output_when_identity_port_captures() raises:
    # Given: A retained independent expected identity, altered answer and absent output.
    var answer: List[UInt8] = [1, 2]
    var altered: List[UInt8] = [1, 3]
    # When: Each invalid payload crosses the same identity-capture boundary.
    var invented = _refusal(altered, answer, answer)
    var absent = _refusal(answer, List[UInt8](), answer)
    # Then: No observed bytes bless an expectation and no empty output survives.
    assert_equal(invented, String("selftest_expected_output_payload_mismatch"))
    assert_equal(absent, String("selftest_observed_output_missing"))


def test_should_preserve_numeric_pack_order_without_pass_when_build_provider_selects_retained_resources() raises:
    # Given: Explicit private build-owned resources, not caller-selected request data.
    # When: Actual forward/backward packs are paired with independent references.
    var facts = _numeric_identity_facts()
    # Then: Phase order and payload identities survive; TOL-001 stays NoEvidence.
    var expected: List[String] = [
        "phase01_expected_forward",
        "no_evidence",
        "phase01_expected_backward",
        "no_evidence",
    ]
    assert_equal(facts, expected)


def test_should_refuse_changed_output_when_actual_retained_bytes_are_mutated() raises:
    # Given: One captured actual payload paired with its independent answer.
    var bytes: List[UInt8] = [1, 2]
    var refusal = String("not_refused")
    # When: Actual retained bytes change after identity capture.
    try:
        var pair = _pair(bytes, bytes, bytes)
        pair.observed_bytes[0] ^= UInt8(1)
        _ = project_selftest_output_identity(pair, False)
    except error:
        refusal = error.message()
    # Then: The writer never publishes the stale observed digest.
    assert_equal(refusal, String("selftest_output_identity_pair_changed"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
