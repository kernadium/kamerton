"""Actual private native train composition over ordinary admitted artifacts."""

from std.testing import TestSuite
from tests.max_gpu.native.max_gpu_native_train_support import (
    _exercise_native_train,
)


def test_should_execute_two_resident_steps_when_native_train_uses_fp32() raises:
    # Given: The helper authenticates a two-step fp32 MAX train invocation.
    # When: Each native train step consumes the current resident state.
    _exercise_native_train("fp32")
    # Then: The helper verifies two ordinals and the terminal update count.


def test_should_execute_two_resident_steps_when_native_train_uses_bf16() raises:
    # Given: The helper authenticates a two-step bf16 MAX train invocation.
    # When: Each native train step consumes the current resident state.
    _exercise_native_train("bf16")
    # Then: The helper verifies two ordinals and the terminal update count.


def test_should_return_no_partial_artifacts_when_native_train_overflows_late() raises:
    # Given: The helper injects overflow after an earlier resident train step.
    # When: Native preparation attempts to complete the whole invocation.
    _exercise_native_train("fp32", late_overflow=True)
    # Then: The helper verifies refusal without a partial artifact set.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
