"""Private full graph-roster execution and interim-NoEvidence controls."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _case_reference,
    capture_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    _graph_manifest,
    execute_graph_selftests,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.snapshot.snapshot_json import field
from kamerton_mojo.runner.types import RunnerJsonValue


def _capture() raises -> _AuthenticatedSelftestFixtures:
    try:
        return capture_selftest_fixtures(native_cwd())
    except error:
        raise Error("unexpected_fixture_capture_refusal:" + error.message())


def _execute(
    fixtures: _AuthenticatedSelftestFixtures,
) raises -> List[_NumericSelftestResult]:
    try:
        return execute_graph_selftests(native_cwd(), fixtures)
    except error:
        raise Error("unexpected_graph_selftest_refusal:" + error.message())


def _graph_refusal(
    fixtures: _AuthenticatedSelftestFixtures, row: RunnerJsonValue
) -> String:
    try:
        _ = _graph_manifest(fixtures, row, "fp32")
    except error:
        return error.message()
    return "not_refused"


def _role_refusal(fixtures: _AuthenticatedSelftestFixtures) -> String:
    try:
        var row = field(fixtures.route_templates()[0], "row")
        var manifest = _graph_manifest(fixtures, row, "bf16")
        _ = _case_reference(manifest, "apply01_next_parameters")
    except error:
        return error.message()
    return "not_refused"


def _cross_mode_refusal(
    fixtures: _AuthenticatedSelftestFixtures,
) raises -> String:
    try:
        return _graph_refusal(
            fixtures, field(fixtures.route_templates()[0], "row")
        )
    except error:
        raise Error("unexpected_template_read_refusal:" + error.message())


def test_should_execute_both_graph_modes_without_qualifying_interim_tolerances_when_selected_fixtures_authenticate() raises:
    # Given: Exactly the selected build-owned common and numerical fixture inventory.
    var fixtures = _capture()
    # When: Both private CPU modes execute their actual forward and backward owners.
    var results = _execute(fixtures)
    # Then: Four nonempty phase identities exist, but none claims TOL-001 PASS.
    assert_equal(len(results), 4)
    var modes: List[String] = ["bf16", "bf16", "fp32", "fp32"]
    var phases: List[String] = [
        "canonical_forward_v1",
        "canonical_backward_v1",
        "canonical_forward_v1",
        "canonical_backward_v1",
    ]
    for index in range(len(results)):
        assert_equal(
            results[index].fixture_id, String("graph_case1a_forward_backward")
        )
        assert_equal(results[index].numeric_mode, modes[index])
        assert_equal(results[index].phase, phases[index])
        assert_equal(results[index].disposition, String("no_evidence"))
        assert_equal(results[index].observed_byte_count > 0, True)
        assert_equal(len(results[index].expected_sha256.as_bytes()), 64)
        assert_equal(len(results[index].observed_sha256.as_bytes()), 64)
        assert_equal(len(results[index].tolerance_sha256.as_bytes()), 64)
        assert_equal(
            results[index].comparison_count,
            UInt64(3) if index % 2 == 0 else UInt64(14),
        )


def test_should_refuse_cross_mode_source_selection_when_graph_template_is_for_another_mode() raises:
    # Given: The first graph template is authenticated as bf16, not fp32.
    var fixtures = _capture()
    # When: That source is requested as a different numeric mode.
    var refusal = _cross_mode_refusal(fixtures)
    # Then: Source identity rejection occurs before graph execution or output collection.
    assert_equal(refusal, String("selftest_graph_source_inventory_mismatch"))


def test_should_refuse_absent_case_roles_when_expected_output_is_not_in_selected_manifest() raises:
    # Given: The authenticated case-1a graph manifest contains no optimizer output.
    var fixtures = _capture()
    # When: A missing optimizer role is requested through the same existing CAS binding.
    var refusal = _role_refusal(fixtures)
    # Then: Missing selected data cannot turn into an empty numerical comparison.
    assert_equal(
        refusal, String("selftest_case_role_missing:apply01_next_parameters")
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
