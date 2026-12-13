"""Current RAM-owned multi-step train and whole-invocation failure controls.

The existing source exchanges typed candidate state between steps and only
publishes terminal state artifacts. No residency claim comes from GPU names.
"""

from std.testing import TestSuite
from tests.max_gpu.native.max_gpu_native_train_support import (
    _exercise_native_train,
)


def test_should_train_two_steps_when_cpu_state_uses_fp32() raises:
    # Given: The fixture selects CPU execution and fp32 RAM-owned state.
    # When: Two train steps exchange the current typed candidate state.
    _exercise_native_train("fp32", cpu=True)
    # Then: The fixture verifies the terminal artifacts and both step transitions.


def test_should_train_two_steps_when_cpu_state_uses_bf16() raises:
    # Given: The fixture selects CPU execution and bf16 RAM-owned state.
    # When: Two train steps exchange the current typed candidate state.
    _exercise_native_train("bf16", cpu=True)
    # Then: The fixture verifies the terminal artifacts and both step transitions.


def test_should_publish_no_partial_artifacts_when_cpu_train_overflows_late() raises:
    # Given: The CPU fp32 fixture injects overflow after an earlier train step.
    # When: The whole invocation attempts to publish its terminal state.
    _exercise_native_train("fp32", late_overflow=True, cpu=True)
    # Then: The fixture verifies refusal without any partial terminal artifacts.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
