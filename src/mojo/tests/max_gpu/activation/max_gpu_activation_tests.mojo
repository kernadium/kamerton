"""Physical BDD tests for one complete resident GRAPH-001 block."""

from max.gpu.host import (
    DeviceContext,
)
from std.memory import (
    bitcast,
)
from std.testing import (
    assert_equal,
    TestSuite,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
    enqueue_max_gpu_rms_norm,
    enqueue_max_gpu_swiglu,
)
from tests.max_gpu.max_gpu_host_buffer_support import (
    _bfloat16_result_storage_bits,
    _copy_bfloat16_bits_to_host_buffer,
)
from tests.tensor_view_support import _assert_bits
from tests.max_gpu.activation.max_gpu_activation_block_support import (
    _thread_count,
    _device_block_stores,
    _cpu_block_stores,
)
from tests.max_gpu.activation.max_gpu_activation_bfloat16_support import (
    _bf16_bits,
    _execute_bfloat16_rms,
    _cpu_bfloat16_rms,
)


def _report_block_route_diagnostic(
    actual: List[List[UInt64]], expected: List[List[UInt64]]
):
    var operators: List[String] = [
        "mean_square",
        "inverse_root_mean_square",
        "normalized",
        "up_projection",
        "gate_projection",
        "swiglu",
        "down_projection",
        "residual",
    ]
    for operator_index in range(len(operators)):
        for value_index in range(len(actual[operator_index])):
            if (
                actual[operator_index][value_index]
                != expected[operator_index][value_index]
            ):
                print(
                    "MAX_GPU_BLOCK_DIAGNOSTIC accuracy=NoEvidence first_operator=",
                    operators[operator_index],
                    " index=",
                    value_index,
                    " gpu_bits=",
                    actual[operator_index][value_index],
                    " cpu_bits=",
                    expected[operator_index][value_index],
                    sep="",
                )
                return
    print("MAX_GPU_BLOCK_DIAGNOSTIC accuracy=NoEvidence stores_match=True")


def test_should_repeat_exact_bits_when_complete_prenorm_swiglu_block_stays_resident() raises:
    # Given: One fixed two-row fp32 GRAPH-001 block fixture.
    var expected = _cpu_block_stores()
    # When: Every block operator executes in order without an intermediate copy.
    var first = _device_block_stores()
    var repeated = _device_block_stores()
    # Then: Every resident GPU store repeats bitwise; cross-route accuracy is NoEvidence.
    assert_equal(len(first), len(expected))
    assert_equal(len(repeated), len(expected))
    for operator_index in range(len(first)):
        assert_equal(len(first[operator_index]), len(expected[operator_index]))
        _assert_bits(first[operator_index], repeated[operator_index])
    _report_block_route_diagnostic(first, expected)
    print("MAX_GPU_BLOCK_PHYSICAL values=", first[7], sep="")
    print("MAX_GPU_BLOCK_CPU_DIAGNOSTIC values=", expected[7], sep="")


def test_should_store_only_compound_bfloat16_swiglu_on_physical_gpu_when_executing_the_raw_gate_compound_store() raises:
    # Given: Exact BF16 operands separating a raw-gate compound store from two stores.
    var context = open_max_gpu_device_context()
    if context.api() != "hip":
        raise Error("physical HIP device is unavailable")
    var up_host = context.enqueue_create_host_buffer[DType.bfloat16](1)
    var gate_host = context.enqueue_create_host_buffer[DType.bfloat16](1)
    context.synchronize()
    _copy_bfloat16_bits_to_host_buffer([UInt16(0x4040)], up_host)
    _copy_bfloat16_bits_to_host_buffer([UInt16(0xC080)], gate_host)
    var up = context.enqueue_create_buffer[DType.bfloat16](1)
    var gate = context.enqueue_create_buffer[DType.bfloat16](1)
    var output = context.enqueue_create_buffer[DType.bfloat16](1)
    context.enqueue_copy(dst_buf=up, src_buf=up_host)
    context.enqueue_copy(dst_buf=gate, src_buf=gate_host)
    # When: The raw gate and up projection are consumed by one compound store.
    enqueue_max_gpu_swiglu[DType.bfloat16](
        context, up, gate, output, 1, _thread_count()
    )
    var observed = context.enqueue_create_host_buffer[DType.bfloat16](1)
    context.enqueue_copy(dst_buf=observed, src_buf=output)
    context.synchronize()
    # Then: 3*SiLU(-4) stores BE5D, not the prohibited two-store BE5C.
    _assert_bits(_bfloat16_result_storage_bits(observed, 1), [UInt64(0xBE5D)])


def test_should_record_rms_overflow_even_when_normalization_masks_it() raises:
    # Given: A finite residual whose square sum overflows before inverse scaling.
    var context = open_max_gpu_device_context()
    var maximum = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    var residual_host = context.enqueue_create_host_buffer[DType.float32](1)
    var scale_host = context.enqueue_create_host_buffer[DType.float32](1)
    var status_host = context.enqueue_create_host_buffer[DType.int32](1)
    var residual = context.enqueue_create_buffer[DType.float32](1)
    var scale = context.enqueue_create_buffer[DType.float32](1)
    var normalized = context.enqueue_create_buffer[DType.float32](1)
    var mean_square = context.enqueue_create_buffer[DType.float32](1)
    var inverse_root = context.enqueue_create_buffer[DType.float32](1)
    var status = context.enqueue_create_buffer[DType.int32](1)
    context.synchronize()
    residual_host[0] = maximum
    scale_host[0] = 1.0
    status_host[0] = 0
    context.enqueue_copy(dst_buf=residual, src_buf=residual_host)
    context.enqueue_copy(dst_buf=scale, src_buf=scale_host)
    context.enqueue_copy(dst_buf=status, src_buf=status_host)
    # When: RMSNorm executes and its ordered statistic store is scanned on device.
    enqueue_max_gpu_rms_norm[DType.float32](
        context,
        residual,
        scale,
        normalized,
        mean_square,
        inverse_root,
        1,
        1,
        0.000001,
        _thread_count(),
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context,
        mean_square,
        1,
        status,
        17,
    )
    context.enqueue_copy(dst_buf=status_host, src_buf=status)
    context.synchronize()
    # Then: The first failing materialized operation is retained without atomics.
    assert_equal(status_host[0], Int32(17))


def test_should_match_fixed_bfloat16_rms_known_answer_on_physical_gpu_when_executing_a_tie_sensitive_normalized_store() raises:
    # Given: A bf16 row whose final normalized store is an odd-even RNE tie.
    var expected_normalized: List[UInt64] = [UInt64(0x3F42), UInt64(0xBE00)]
    var expected_mean_square: List[UInt64] = [UInt64(0x3FA00000)]
    var expected_inverse_root: List[UInt64] = [UInt64(0x3F000000)]
    var independent_cpu = _cpu_bfloat16_rms(
        [UInt64(0x3FC0), UInt64(0x3F00)],
        [UInt64(0x3F81), UInt64(0xBF00)],
        UInt64(1),
        UInt64(2),
        2.75,
    )
    # When: The shared ordered RMS body executes twice over bf16 device storage.
    var first = _execute_bfloat16_rms(
        _bf16_bits([UInt64(0x3FC0), UInt64(0x3F00)]),
        _bf16_bits([UInt64(0x3F81), UInt64(0xBF00)]),
        1,
        2,
        2.75,
    )
    var repeated = _execute_bfloat16_rms(
        _bf16_bits([UInt64(0x3FC0), UInt64(0x3F00)]),
        _bf16_bits([UInt64(0x3F81), UInt64(0xBF00)]),
        1,
        2,
        2.75,
    )
    # Then: Bf16 output and both fp32 statistic stores match fixed CPU evidence.
    _assert_bits(independent_cpu.normalized_storage_bits, expected_normalized)
    _assert_bits(independent_cpu.mean_square_storage_bits, expected_mean_square)
    _assert_bits(
        independent_cpu.inverse_root_storage_bits, expected_inverse_root
    )
    _assert_bits(first.normalized_storage_bits, expected_normalized)
    _assert_bits(first.mean_square_storage_bits, expected_mean_square)
    _assert_bits(first.inverse_root_storage_bits, expected_inverse_root)
    _assert_bits(repeated.normalized_storage_bits, expected_normalized)
    _assert_bits(repeated.mean_square_storage_bits, expected_mean_square)
    _assert_bits(repeated.inverse_root_storage_bits, expected_inverse_root)
    assert_equal(first.status, Int32(0))
    assert_equal(repeated.status, Int32(0))
    assert_equal(first.device_api, "hip")
    assert_equal(first.device_name.byte_length() > 0, True)
    assert_equal(first.compile_target.byte_length() > 0, True)
    print(
        "MAX_GPU_BF16_RMS_PHYSICAL device=",
        first.device_name,
        " api=",
        first.device_api,
        " target=",
        first.compile_target,
        sep="",
    )


def test_should_preserve_bfloat16_subnormal_through_rms_store_when_normalizing_the_minimum_positive_subnormal() raises:
    # Given: The minimum positive bf16 subnormal with exact unit statistics.
    var residual = _bf16_bits([UInt64(0x0001)])
    var scale = _bf16_bits([UInt64(0x3F80)])
    # When: The physical bf16 RMS route normalizes and stores the single lane.
    var result = _execute_bfloat16_rms(residual, scale, 1, 1, 1.0)
    # Then: The activation subnormal survives and statistics remain exact fp32.
    assert_equal(result.status, Int32(0))
    _assert_bits(result.normalized_storage_bits, [UInt64(0x0001)])
    _assert_bits(result.mean_square_storage_bits, [UInt64(0x00000000)])
    _assert_bits(result.inverse_root_storage_bits, [UInt64(0x3F800000)])


def test_should_withhold_bfloat16_rms_outputs_when_finite_math_overflows() raises:
    # Given: Finite bf16 fixtures overflowing statistics and normalized output.
    var statistic_overflow = _execute_bfloat16_rms(
        _bf16_bits([UInt64(0x7F7F)]),
        _bf16_bits([UInt64(0x3F80)]),
        1,
        1,
        1.0,
    )
    var normalized_overflow = _execute_bfloat16_rms(
        _bf16_bits([UInt64(0x3F80), UInt64(0x0000)]),
        _bf16_bits([UInt64(0x7F7F), UInt64(0x3F80)]),
        1,
        2,
        0.000001,
    )
    # When: Each declared store is scanned before the helper publishes bytes.
    var recovered = _execute_bfloat16_rms(
        _bf16_bits([UInt64(0x3FC0), UInt64(0x3F00)]),
        _bf16_bits([UInt64(0x3F81), UInt64(0xBF00)]),
        1,
        2,
        2.75,
    )
    # Then: First-store status is stable, no failed bytes escape, and retry works.
    assert_equal(statistic_overflow.status, Int32(21))
    assert_equal(len(statistic_overflow.normalized_storage_bits), 0)
    assert_equal(len(statistic_overflow.mean_square_storage_bits), 0)
    assert_equal(len(statistic_overflow.inverse_root_storage_bits), 0)
    assert_equal(normalized_overflow.status, Int32(23))
    assert_equal(len(normalized_overflow.normalized_storage_bits), 0)
    assert_equal(len(normalized_overflow.mean_square_storage_bits), 0)
    assert_equal(len(normalized_overflow.inverse_root_storage_bits), 0)
    assert_equal(recovered.status, Int32(0))
    _assert_bits(
        recovered.normalized_storage_bits,
        [UInt64(0x3F42), UInt64(0xBE00)],
    )


def test_should_detect_non_finite_tail_and_keep_first_code_when_scanning_multiple_blocks() raises:
    # Given: 257 elements spanning multiple blocks with Inf only at tail index 256
    # and a subsequent overflowing buffer scanned with a different failure code.
    var element_count = 257
    var context = open_max_gpu_device_context()
    var first_host = context.enqueue_create_host_buffer[DType.float32](
        element_count
    )
    var second_host = context.enqueue_create_host_buffer[DType.float32](
        element_count
    )
    var status_host = context.enqueue_create_host_buffer[DType.int32](1)
    var first = context.enqueue_create_buffer[DType.float32](element_count)
    var second = context.enqueue_create_buffer[DType.float32](element_count)
    var status = context.enqueue_create_buffer[DType.int32](1)
    context.synchronize()
    var infinity = bitcast[DType.float32](UInt32(0x7F800000))
    for index in range(element_count):
        first_host[index] = 1.0
        second_host[index] = infinity
    first_host[element_count - 1] = infinity
    status_host[0] = 0
    context.enqueue_copy(dst_buf=first, src_buf=first_host)
    context.enqueue_copy(dst_buf=second, src_buf=second_host)
    context.enqueue_copy(dst_buf=status, src_buf=status_host)
    # When: Both buffers run through parallel finite scans on the ordered stream.
    enqueue_max_gpu_finite_scan[DType.float32](
        context,
        first,
        element_count,
        status,
        31,
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context,
        second,
        element_count,
        status,
        47,
    )
    context.enqueue_copy(dst_buf=status_host, src_buf=status)
    context.synchronize()
    # Then: Multi-block threads catch index 256 and retain the first code (31).
    assert_equal(status_host[0], Int32(31))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
