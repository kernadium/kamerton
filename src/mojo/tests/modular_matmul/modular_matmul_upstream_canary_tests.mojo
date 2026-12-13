"""Removal canary for Modular#7246, never a passing engine-output comparison."""

from std.testing import assert_equal, TestSuite
from tests.modular_matmul.modular_matmul_suitability_probe import _gpu_case


def test_should_observe_row_zero_only_when_upstream_transposed_gemv_remains_broken() raises:
    # Given: The original upstream form at the failing shape on HIP.
    # When: Both dtypes deliberately bypass the shared same-bytes rewrite.
    var bfloat16 = _gpu_case[DType.bfloat16, True, True](3, 1, 7)
    var binary32 = _gpu_case[DType.float32, True, True](3, 1, 7)
    # Then: Row zero is correct and two later declared rows remain sentinels.
    # An upstream upgrade writing all rows MUST fail; remove branch and canary.
    assert_equal(bfloat16, binary32)
    assert_equal(len(bfloat16), 3)
    assert_equal(bfloat16[1], UInt16(0x7FC1))
    assert_equal(bfloat16[2], UInt16(0x7FC1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
