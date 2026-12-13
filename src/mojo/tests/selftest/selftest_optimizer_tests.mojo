"""Existing selected independent-start optimizer-roster controls."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    capture_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_optimizer import (
    _optimizer_row,
    execute_optimizer_selftests,
)


def _capture() raises -> _AuthenticatedSelftestFixtures:
    try:
        return capture_selftest_fixtures(native_cwd())
    except error:
        raise Error("unexpected_fixture_capture_refusal:" + error.message())


def _execute(
    fixtures: _AuthenticatedSelftestFixtures,
) raises -> List[_NumericSelftestResult]:
    try:
        return execute_optimizer_selftests(native_cwd(), fixtures)
    except error:
        raise Error("unexpected_optimizer_selftest_refusal:" + error.message())


def test_should_execute_all_independent_start_applies_without_qualifying_tolerances_when_optimizer_templates_authenticate() raises:
    # Given: Both selected optimizer variants and four authenticated starts per mode.
    var fixtures = _capture()
    # When: OPT-STATE-001 transitions consume the selected gradients and freeze selections.
    var results = _execute(fixtures)
    # Then: Both output packs exist for all sixteen applies; interim TOL-001 is not PASS.
    assert_equal(len(results), 32)
    for index in range(len(results)):
        assert_equal(results[index].fixture_id, String("optimizer_apply_kat"))
        assert_equal(
            results[index].numeric_mode,
            String("bf16") if index < 16 else String("fp32"),
        )
        assert_equal(results[index].disposition, String("no_evidence"))
        assert_equal(results[index].observed_byte_count > 0, True)
        assert_equal(results[index].comparison_count > 0, True)
        assert_equal(len(results[index].observed_sha256.as_bytes()), 64)


def test_should_refuse_unselected_numeric_mode_when_optimizer_route_has_no_template() raises:
    # Given: Only fp32 and bf16 templates exist in the selected authenticated inventory.
    var fixtures = _capture()
    var refusal = String("not_refused")
    # When: The collector is asked to select an unregistered execution dtype.
    try:
        _ = _optimizer_row(fixtures, "fp16")
    except error:
        refusal = error.message()
    # Then: It cannot invent a route or reuse another mode's expected objects.
    assert_equal(refusal, String("selftest_optimizer_route_missing"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
