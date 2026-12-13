"""Actual selected MAX GPU phases retain bytes without claiming numerical PASS."""

from std.testing import assert_equal, TestSuite
from std.sys import is_defined
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    execute_max_gpu_graph_selftests,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    capture_private_max_build_inputs,
)


def _emit_numeric_observation(result: _NumericSelftestResult) raises:
    # Optional development transport into the existing canonical role judge;
    # the engine selftest itself must retain its unqualified disposition.
    comptime if is_defined["KAMERTON_CAPTURE_GRAPH_OBSERVATIONS"]():
        var alphabet_owner = String("0123456789abcdef")
        var alphabet = alphabet_owner.as_bytes()
        var encoded = List[UInt8](capacity=2 * len(result.observed_bytes))
        for value in result.observed_bytes:
            encoded.append(alphabet[Int(value >> UInt8(4))])
            encoded.append(alphabet[Int(value & UInt8(0x0F))])
        print(
            "MOJO_GRAPH_OBSERVATION",
            result.numeric_mode,
            result.phase,
            result.expected_sha256,
            result.tolerance_sha256,
            result.observed_sha256,
            result.observed_byte_count,
            String(from_utf8=encoded),
        )


def _exercise(mode: String) raises:
    var results: List[_NumericSelftestResult]
    var repeated: List[_NumericSelftestResult]
    try:
        var selected = capture_private_max_build_inputs(native_cwd())
        results = execute_max_gpu_graph_selftests(
            native_cwd(), selected.fixtures, mode
        )
        repeated = execute_max_gpu_graph_selftests(
            native_cwd(), selected.fixtures, mode
        )
    except error:
        raise Error("max_graph_selftest_refused:" + error.message())
    assert_equal(len(results), 2)
    assert_equal(len(repeated), 2)
    for index in range(2):
        assert_equal(results[index].numeric_mode, mode)
        assert_equal(
            results[index].phase,
            "canonical_forward_v1" if index == 0 else "canonical_backward_v1",
        )
        assert_equal(results[index].disposition, "no_evidence")
        assert_equal(
            results[index].comparison_count,
            UInt64(3) if index == 0 else UInt64(14),
        )
        assert_equal(
            results[index].observed_byte_count,
            UInt64(len(results[index].observed_bytes)),
        )
        var observed_digest: String
        try:
            observed_digest = _digest(results[index].observed_bytes)
        except _:
            raise Error("max_graph_selftest_bytes_refused")
        assert_equal(observed_digest, results[index].observed_sha256)
        assert_equal(repeated[index].numeric_mode, results[index].numeric_mode)
        assert_equal(repeated[index].phase, results[index].phase)
        assert_equal(repeated[index].disposition, "no_evidence")
        assert_equal(
            repeated[index].expected_sha256, results[index].expected_sha256
        )
        assert_equal(
            repeated[index].tolerance_sha256, results[index].tolerance_sha256
        )
        assert_equal(repeated[index].observed_sha256, observed_digest)
        assert_equal(
            repeated[index].observed_bytes, results[index].observed_bytes
        )
        _emit_numeric_observation(results[index])


def test_should_collect_actual_phases_as_no_evidence_when_max_graph_mode_is_fp32() raises:
    # Given: Authenticated fp32 graph fixtures and the selected private MAX route.
    # When: The collector executes forward and backward and captures both packs.
    _exercise("fp32")
    # Then: The helper verifies actual phase identities without qualifying tolerances.


def test_should_collect_actual_phases_as_no_evidence_when_max_graph_mode_is_bf16() raises:
    # Given: Authenticated bf16 graph fixtures and the selected private MAX route.
    # When: The collector executes forward and backward and captures both packs.
    _exercise("bf16")
    # Then: The helper verifies actual phase identities without qualifying tolerances.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
