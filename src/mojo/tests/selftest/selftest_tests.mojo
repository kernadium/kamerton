"""Private complete selected-route selftest orchestration and output retention."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.selftest.selftest import (
    _InternalSelftestResult,
    _require_collected_results,
    execute_internal_selftest,
)
from kamerton_mojo.runner.selftest.selftest_common import (
    _CommonSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)


def _execute() raises -> _InternalSelftestResult:
    try:
        return execute_internal_selftest(native_cwd(), "fp32")
    except error:
        raise Error("unexpected_internal_selftest_refusal:" + error.message())


def _result_refusal(result: _InternalSelftestResult) -> String:
    try:
        _require_collected_results(
            result.common, result.graph, result.optimizer, result.numeric_mode
        )
    except error:
        return error.message()
    return "not_refused"


def test_should_retain_six_selected_purposes_without_numerical_pass_when_actual_cpu_route_executes() raises:
    # Given: A single selected private CPU fp32 route and its exact authenticated roster.
    # When: The coordinator executes four common rows and both numerical purposes.
    var result = _execute()
    # Then: Actual bytes survive orchestration and no numeric qualification is invented.
    assert_equal(result.disposition, String("no_evidence"))
    assert_equal(result.numeric_mode, String("fp32"))
    assert_equal(len(result.common), 4)
    assert_equal(len(result.graph), 2)
    assert_equal(len(result.optimizer), 16)
    for index in range(len(result.common)):
        assert_equal(
            UInt64(len(result.common[index].observed_bytes)),
            result.common[index].byte_count,
        )
    for index in range(len(result.graph)):
        assert_equal(
            UInt64(len(result.graph[index].observed_bytes)),
            result.graph[index].observed_byte_count,
        )
    for index in range(len(result.optimizer)):
        assert_equal(
            UInt64(len(result.optimizer[index].observed_bytes)),
            result.optimizer[index].observed_byte_count,
        )


def test_should_refuse_empty_roster_when_no_actual_output_was_collected() raises:
    # Given: No common, graph or optimizer evidence was collected.
    var common = List[_CommonSelftestResult]()
    var graph = List[_NumericSelftestResult]()
    var optimizer = List[_NumericSelftestResult]()
    var refusal = String("not_refused")
    # When: The same completion boundary receives those empty results.
    try:
        _require_collected_results(common, graph, optimizer, "fp32")
    except error:
        refusal = error.message()
    # Then: An empty denominator never becomes success or a completed selftest.
    assert_equal(refusal, String("selftest_internal_roster_incomplete"))


def test_should_refuse_promoted_or_corrupted_results_when_actual_selftest_evidence_is_altered() raises:
    # Given: The complete actual source-generated six-purpose result passes validation.
    var result = _execute()
    assert_equal(_result_refusal(result), String("not_refused"))
    # When: Interim graph evidence is promoted, then common observed bytes are corrupted.
    result.graph[0].disposition = "passed"
    var promoted = _result_refusal(result)
    result.graph[0].disposition = "no_evidence"
    result.common[0].observed_bytes[0] ^= UInt8(1)
    var corrupted = _result_refusal(result)
    # Then: Neither a hand-written PASS nor mismatched retained bytes crosses completion.
    assert_equal(promoted, String("selftest_internal_graph_result_mismatch"))
    assert_equal(corrupted, String("selftest_internal_exact_output_mismatch"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
