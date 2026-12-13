"""Physical GPU tests for parallel FP32 optimizer state validation."""

from max.gpu.host import DeviceContext
from std.collections import List
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_reset_adapter import (
    enqueue_max_gpu_validate_reset_fp32_state,
)
from kamerton_mojo.engine.max_gpu.max_gpu_backend_ops import (
    gpu_upload_f32 as _upload_values,
    gpu_upload_scalars as _upload_scalars,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_int32,
)

comptime _NONFINITE_CODE = Int32(11)
comptime _INVALID_CODE = Int32(22)
comptime _PRIOR_STATUS = Int32(99)
comptime _ELEMENT_COUNT = 520
comptime _QUIET_NAN_BITS = UInt32(0x7FC00000)
comptime _POSITIVE_INF_BITS = UInt32(0x7F800000)
comptime _NEGATIVE_ZERO_BITS = UInt32(0x80000000)


def _run_validator(
    context: DeviceContext,
    values: List[Float32],
    second_moment: Bool,
    cohort_product: Bool,
    initial_status: Int32 = Int32(0),
) raises -> Int32:
    var device_values = _upload_values(context, values)
    var status = _upload_scalars(context, [initial_status])
    enqueue_max_gpu_validate_reset_fp32_state(
        context,
        device_values,
        second_moment,
        cohort_product,
        status,
        _NONFINITE_CODE,
        _INVALID_CODE,
    )
    context.synchronize()
    return _device_int32(context, status)


def test_should_report_lowest_index_failure_when_second_moment_has_both_error_kinds() raises:
    # Given: A 520-element second-moment tensor spanning three 256-thread strides.
    var context = open_max_gpu_device_context()
    var nan_value = bitcast[DType.float32](_QUIET_NAN_BITS)
    var negative_value = Float32(-0.5)

    var invalid_first = List[Float32](length=_ELEMENT_COUNT, fill=Float32(0.25))
    invalid_first[17] = negative_value
    invalid_first[300] = nan_value

    var nonfinite_first = List[Float32](
        length=_ELEMENT_COUNT, fill=Float32(0.25)
    )
    nonfinite_first[17] = nan_value
    nonfinite_first[300] = negative_value

    var tail_invalid_first = List[Float32](
        length=_ELEMENT_COUNT, fill=Float32(0.25)
    )
    tail_invalid_first[515] = negative_value
    tail_invalid_first[518] = nan_value

    # When: The parallel FP32 state validator scans each tensor on GPU.
    var observed_invalid_first = _run_validator(
        context, invalid_first, True, False
    )
    var observed_nonfinite_first = _run_validator(
        context, nonfinite_first, True, False
    )
    var observed_tail_invalid_first = _run_validator(
        context, tail_invalid_first, True, False
    )

    # Then: Each scan reports the failure code of the strictly lowest index.
    assert_equal(observed_invalid_first, _INVALID_CODE)
    assert_equal(observed_nonfinite_first, _NONFINITE_CODE)
    assert_equal(observed_tail_invalid_first, _INVALID_CODE)


def test_should_report_lowest_index_failure_when_cohort_product_has_both_error_kinds() raises:
    # Given: A 520-element cohort-product tensor with out-of-range and infinite values.
    var context = open_max_gpu_device_context()
    var inf_value = bitcast[DType.float32](_POSITIVE_INF_BITS)
    var above_one = Float32(1.25)
    var negative_zero = bitcast[DType.float32](_NEGATIVE_ZERO_BITS)

    var invalid_first = List[Float32](length=_ELEMENT_COUNT, fill=Float32(0.5))
    invalid_first[255] = negative_zero
    invalid_first[256] = inf_value

    var nonfinite_first = List[Float32](
        length=_ELEMENT_COUNT, fill=Float32(0.5)
    )
    nonfinite_first[255] = inf_value
    nonfinite_first[256] = above_one

    # When: The parallel FP32 state validator checks cohort-product bounds.
    var observed_invalid_first = _run_validator(
        context, invalid_first, False, True
    )
    var observed_nonfinite_first = _run_validator(
        context, nonfinite_first, False, True
    )

    # Then: The lowest failing index determines the reported status code.
    assert_equal(observed_invalid_first, _INVALID_CODE)
    assert_equal(observed_nonfinite_first, _NONFINITE_CODE)


def test_should_preserve_prior_failure_status_when_fp32_state_validator_runs() raises:
    # Given: A preset non-zero status and a tensor containing invalid and NaN values.
    var context = open_max_gpu_device_context()
    var values = List[Float32](length=_ELEMENT_COUNT, fill=Float32(0.0))
    values[3] = bitcast[DType.float32](_QUIET_NAN_BITS)
    values[400] = Float32(-2.0)

    # When: The validator runs with a prior failure already recorded.
    var observed = _run_validator(
        context, values, True, False, initial_status=_PRIOR_STATUS
    )

    # Then: The existing status code is left untouched.
    assert_equal(observed, _PRIOR_STATUS)


def test_should_accept_valid_multi_stride_fp32_state_when_all_elements_are_in_domain() raises:
    # Given: Valid 520-element second-moment (with -0.0) and cohort-product tensors.
    var context = open_max_gpu_device_context()
    var second_moment = List[Float32](length=_ELEMENT_COUNT, fill=Float32(0.5))
    second_moment[0] = bitcast[DType.float32](_NEGATIVE_ZERO_BITS)
    second_moment[519] = Float32(4.0)

    var cohort_product = List[Float32](length=_ELEMENT_COUNT, fill=Float32(0.5))
    cohort_product[0] = Float32(0.0)
    cohort_product[519] = Float32(1.0)

    # When: Both valid tensors are checked on GPU.
    var second_status = _run_validator(context, second_moment, True, False)
    var cohort_status = _run_validator(context, cohort_product, False, True)

    # Then: Both scans succeed with status 0.
    assert_equal(second_status, Int32(0))
    assert_equal(cohort_status, Int32(0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
