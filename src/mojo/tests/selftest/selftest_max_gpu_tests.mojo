"""Actual selected MAX six-purpose join; no fabricated numerical verdict."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.selftest.selftest import _InternalSelftestResult
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    capture_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu import (
    execute_internal_max_gpu_selftest,
)
from tests.selftest.selftest_tests import _result_refusal


def test_should_join_actual_selected_max_purposes_when_evidence_is_exact_and_refuse_mutations() raises:
    # Given: One private fp32 route and the complete authenticated retained roster.
    var result: _InternalSelftestResult
    var inventory_sha256: String
    # When: Four common owners and actual MAX GPU model/optimizer owners execute.
    try:
        result = execute_internal_max_gpu_selftest(native_cwd(), "fp32")
        inventory_sha256 = capture_selftest_fixtures(
            native_cwd()
        ).inventory_sha256()
    except error:
        raise Error("max_six_purpose_selftest_refused:" + error.message())
    # Then: All actual bytes survive the join, with no numerical PASS inference.
    assert_equal(
        result.fixture_inventory_sha256,
        inventory_sha256,
    )
    assert_equal(result.numeric_mode, "fp32")
    assert_equal(result.disposition, "no_evidence")
    assert_equal(len(result.common), 4)
    assert_equal(len(result.graph), 2)
    assert_equal(len(result.optimizer), 16)
    assert_equal(_result_refusal(result), "not_refused")
    result.optimizer[0].disposition = "passed"
    assert_equal(
        _result_refusal(result), "selftest_internal_optimizer_result_mismatch"
    )
    result.optimizer[0].disposition = "no_evidence"
    result.graph[0].observed_bytes[0] ^= UInt8(1)
    assert_equal(
        _result_refusal(result), "selftest_internal_graph_result_mismatch"
    )
    result.graph[0].observed_bytes[0] ^= UInt8(1)
    result.common[0].observed_bytes[0] ^= UInt8(1)
    assert_equal(
        _result_refusal(result), "selftest_internal_exact_output_mismatch"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
