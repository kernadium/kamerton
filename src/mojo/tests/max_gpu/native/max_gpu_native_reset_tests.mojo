"""Batchless native MAX reset: replay and stamped exact transition checks."""

from std.testing import TestSuite
from tests.max_gpu.native.max_gpu_native_reset_support import (
    _exercise_native_reset,
)


def test_should_publish_exact_batchless_reset_when_native_state_uses_fp32() raises:
    # Given: The helper supplies authenticated fp32 optimizer reset state.
    # When: Native preparation applies the selected batchless reset.
    _exercise_native_reset[False]()
    # Then: PRNG slices, untouched bytes and authenticated state transitions hold.


def test_should_publish_exact_batchless_reset_when_native_state_uses_q8() raises:
    # Given: The helper supplies authenticated mixed q8 optimizer reset state.
    # When: Native preparation applies the selected batchless reset.
    _exercise_native_reset[True]()
    # Then: Exact q8 bytes, PRNG slices and authenticated state transitions hold.


def test_should_refuse_native_reset_when_selection_coordinate_is_invalid() raises:
    # Given: The helper supplies an invalid reset coordinate in its selection.
    # When: Native preparation authenticates the coordinate against model state.
    _exercise_native_reset[False](invalid=True)
    # Then: The helper verifies refusal before executing a device reset.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
