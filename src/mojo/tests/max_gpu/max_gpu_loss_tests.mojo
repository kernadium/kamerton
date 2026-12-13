"""Physical BDD tests for resident GRAPH-001 output and loss kernels."""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import exp, log1p
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.engine.max_gpu.max_gpu_backend_ops import (
    gpu_upload_f32 as _upload_fp32,
    gpu_upload_scalars as _upload_scalars,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_loss_launch import (
    enqueue_max_gpu_mean_row_loss_fp32,
    enqueue_max_gpu_mean_squared_error,
    enqueue_max_gpu_softmax_cross_entropy_rows,
    enqueue_max_gpu_validate_class_indices,
)
from kamerton_mojo.engine.max_gpu.max_gpu_backward_launch import (
    enqueue_max_gpu_cross_entropy_backward,
)
from tests.max_gpu.max_gpu_host_buffer_support import (
    _bfloat16_result_storage_bits,
    _copy_bfloat16_bits_to_host_buffer,
    _result_storage_bits,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _threads_per_block,
    enqueue_max_gpu_biased_projection,
)
from kamerton_mojo.engine._internal.native_gpu_matrix_storage import (
    _MaxGpuMatrixWorkspace,
)
from tests.tensor_view_support import (
    _assert_bits,
    _assert_fp32_scalar_within_ulp,
)


def _thread_count() raises -> Int:
    try:
        return _threads_per_block()
    except error:
        raise Error("unexpected_launch_geometry_refusal:" + error.identifier())


def _upload_uint32(
    context: DeviceContext, values: List[UInt32]
) raises -> DeviceBuffer[DType.uint32]:
    return _upload_scalars[DType.uint32](context, values)


def _upload_bfloat16_bits(
    context: DeviceContext, values: List[UInt16]
) raises -> DeviceBuffer[DType.bfloat16]:
    var host = context.enqueue_create_host_buffer[DType.bfloat16](len(values))
    var device = context.enqueue_create_buffer[DType.bfloat16](len(values))
    context.synchronize()
    _copy_bfloat16_bits_to_host_buffer(values, host)
    context.enqueue_copy(dst_buf=device, src_buf=host)
    context.synchronize()
    return device^


def _zero_status(context: DeviceContext) raises -> DeviceBuffer[DType.int32]:
    var host = context.enqueue_create_host_buffer[DType.int32](1)
    var device = context.enqueue_create_buffer[DType.int32](1)
    context.synchronize()
    host[0] = 0
    context.enqueue_copy(dst_buf=device, src_buf=host)
    context.synchronize()
    return device^


def _read_fp32(
    context: DeviceContext,
    mut device: DeviceBuffer[DType.float32],
    count: Int,
) raises -> List[UInt64]:
    var host = context.enqueue_create_host_buffer[DType.float32](count)
    context.enqueue_copy(dst_buf=host, src_buf=device)
    context.synchronize()
    return _result_storage_bits(host, count)


def _read_bfloat16(
    context: DeviceContext,
    mut device: DeviceBuffer[DType.bfloat16],
    count: Int,
) raises -> List[UInt64]:
    var host = context.enqueue_create_host_buffer[DType.bfloat16](count)
    context.enqueue_copy(dst_buf=host, src_buf=device)
    context.synchronize()
    return _bfloat16_result_storage_bits(host, count)


def _read_status(
    context: DeviceContext, mut device: DeviceBuffer[DType.int32]
) raises -> Int32:
    var host = context.enqueue_create_host_buffer[DType.int32](1)
    context.enqueue_copy(dst_buf=host, src_buf=device)
    context.synchronize()
    return host[0]


def test_should_apply_bias_before_single_head_store_when_projection_has_output_bias() raises:
    # Given: A two-row output projection and a nonzero feature bias.
    var context = open_max_gpu_device_context()
    var input = _upload_fp32(context, [1.5, -2, 0.25, -0.5, 4, 3])
    var weight = _upload_fp32(context, [2, -1, 0.5, -3, 0.25, 2])
    var bias = _upload_fp32(context, [0.25, -0.5])
    var output = context.enqueue_create_buffer[DType.float32](4)
    var status = _zero_status(context)
    # Lifetime: the workspace remains owned through the existing read synchronization.
    var workspace = _MaxGpuMatrixWorkspace(
        context=context, result_extent=4, left_extent=6
    )
    # When: The tiled projection adds bias before its sole output store.
    enqueue_max_gpu_biased_projection[DType.float32](
        context=context,
        workspace=workspace,
        input_device=input,
        weight_device=weight,
        bias_device=bias,
        output_device=output,
        output_rows=2,
        shared_dimension=3,
        output_columns=2,
    )
    enqueue_max_gpu_finite_scan[DType.float32](context, output, 4, status, 1)
    var actual = _read_fp32(context, output, 4)
    # Then: Only the final head result matches the independent exact KAT.
    _assert_bits(
        actual,
        [
            UInt64(0x40AC0000),
            UInt64(0xC0A00000),
            UInt64(0xC0500000),
            UInt64(0x41000000),
        ],
    )
    assert_equal(_read_status(context, status), Int32(0))


def test_should_round_bias_only_at_head_store_when_projection_route_is_bfloat16() raises:
    # Given: Exact bf16 operands separating one affine store from a staged dot.
    var context = open_max_gpu_device_context()
    var input = _upload_bfloat16_bits(context, [UInt16(0x3E07)])
    var weight = _upload_bfloat16_bits(context, [UInt16(0x3E4D)])
    var bias = _upload_bfloat16_bits(context, [UInt16(0x3E8F)])
    var output = context.enqueue_create_buffer[DType.bfloat16](1)
    var status = _zero_status(context)
    # Lifetime: the workspace remains owned through the existing read synchronization.
    var workspace = _MaxGpuMatrixWorkspace(
        context=context, result_extent=1, left_extent=1
    )
    # When: The real biased projection keeps its fp32 dot through bias addition.
    enqueue_max_gpu_biased_projection[DType.bfloat16](
        context=context,
        workspace=workspace,
        input_device=input,
        weight_device=weight,
        bias_device=bias,
        output_device=output,
        output_rows=1,
        shared_dimension=1,
        output_columns=1,
    )
    enqueue_max_gpu_finite_scan[DType.bfloat16](context, output, 1, status, 2)
    # Then: The final store is 3E9D, not the prohibited staged-store 3E9C.
    _assert_bits(_read_bfloat16(context, output, 1), [UInt64(0x3E9D)])
    assert_equal(_read_status(context, status), Int32(0))


def test_should_reduce_exact_mse_when_prediction_and_target_are_resident() raises:
    # Given: The existing all-element MSE fp32 known-answer fixture.
    var context = open_max_gpu_device_context()
    var prediction = _upload_fp32(context, [1, 3, -1, 1])
    var target = _upload_fp32(context, [0, 1, 1, 1])
    var loss = context.enqueue_create_buffer[DType.float32](1)
    var status = _zero_status(context)
    # When: Both inputs are scanned and reduced without an intermediate copy.
    enqueue_max_gpu_finite_scan[DType.float32](
        context, prediction, 4, status, 3
    )
    enqueue_max_gpu_finite_scan[DType.float32](context, target, 4, status, 4)
    enqueue_max_gpu_mean_squared_error[DType.float32](
        context, prediction, target, loss, status, 4
    )
    enqueue_max_gpu_finite_scan[DType.float32](context, loss, 1, status, 5)
    # Then: The scalar is exactly nine quarters and no refusal is recorded.
    _assert_bits(_read_fp32(context, loss, 1), [UInt64(0x40100000)])
    assert_equal(_read_status(context, status), Int32(0))


def test_should_match_known_answers_when_resident_softmax_cross_entropy_executes() raises:
    # Given: The existing stable softmax fp32 known-answer fixture.
    var context = open_max_gpu_device_context()
    var logits = _upload_fp32(context, [2, 0, -1, 3])
    var class_index = _upload_uint32(context, [UInt32(0), UInt32(1)])
    var exponentials = context.enqueue_create_buffer[DType.float32](4)
    var probability = context.enqueue_create_buffer[DType.float32](4)
    var row_loss = context.enqueue_create_buffer[DType.float32](2)
    var loss = context.enqueue_create_buffer[DType.float32](1)
    var status = _zero_status(context)
    var threads = _thread_count()
    # When: Stable row evaluation and ascending batch reduction stay on device.
    enqueue_max_gpu_validate_class_indices(
        context, class_index, status, 2, 2, 7
    )
    enqueue_max_gpu_finite_scan[DType.float32](context, logits, 4, status, 6)
    enqueue_max_gpu_softmax_cross_entropy_rows[DType.float32](
        context,
        logits,
        class_index,
        exponentials,
        probability,
        row_loss,
        status,
        2,
        2,
        threads,
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, exponentials, 4, status, 8
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, probability, 4, status, 9
    )
    enqueue_max_gpu_finite_scan[DType.float32](context, row_loss, 2, status, 10)
    enqueue_max_gpu_mean_row_loss_fp32(context, row_loss, loss, status, 2)
    enqueue_max_gpu_finite_scan[DType.float32](context, loss, 1, status, 11)
    # Then: Probabilities and the batch-mean loss match the canonical CPU KAT.
    _assert_bits(
        _read_fp32(context, probability, 4),
        [
            UInt64(0x3F617BEA),
            UInt64(0x3DF420A9),
            UInt64(0x3C9357D1),
            UInt64(0x3F7B6541),
        ],
    )
    # Independent binary64 reference (pure binary32 exp + log1p within 1 ULP).
    var expected_loss = Float64(0.5) * (
        log1p(exp(Float64(-2.0))) + log1p(exp(Float64(-4.0)))
    )
    _assert_fp32_scalar_within_ulp(
        _read_fp32(context, loss, 1), expected_loss, UInt64(1)
    )
    assert_equal(_read_status(context, status), Int32(0))


def test_should_retain_wide_probability_when_logits_use_bfloat16() raises:
    # Given: A non-half bf16 logit row whose probability changes under bf16 RNE.
    var context = open_max_gpu_device_context()
    var logits = _upload_bfloat16_bits(context, [UInt16(0), UInt16(0xBEC0)])
    var class_index = _upload_uint32(context, [UInt32(0)])
    var exponentials = context.enqueue_create_buffer[DType.float32](2)
    var probability = context.enqueue_create_buffer[DType.float32](2)
    var gradient = context.enqueue_create_buffer[DType.bfloat16](2)
    var row_loss = context.enqueue_create_buffer[DType.float32](1)
    var status = _zero_status(context)
    var threads = _thread_count()
    # When: The bf16-logit route retains its fp32 probability for backward.
    enqueue_max_gpu_validate_class_indices(
        context, class_index, status, 1, 2, 14
    )
    enqueue_max_gpu_softmax_cross_entropy_rows[DType.bfloat16](
        context,
        logits,
        class_index,
        exponentials,
        probability,
        row_loss,
        status,
        1,
        2,
        threads,
    )
    enqueue_max_gpu_cross_entropy_backward[DType.bfloat16](
        context,
        probability,
        class_index,
        gradient,
        1,
        2,
        threads,
    )
    # Then: Route-specific fp32 arithmetic is visible, without a bf16 cache store,
    # and the derivative is narrowed exactly once at its declared output store.
    # These are engine-route bits, not a materialized canonical f64 probability.
    _assert_bits(
        _read_fp32(context, probability, 2),
        [UInt64(0x3F17B900), UInt64(0x3ED08E02)],
    )
    _assert_bits(
        _read_bfloat16(context, gradient, 2),
        [UInt64(0xBED1), UInt64(0x3ED1)],
    )
    assert_equal(_read_status(context, status), Int32(0))


def test_should_record_overflow_before_loss_publication_when_mse_subtraction_overflows() raises:
    # Given: Two finite values whose ordered subtraction overflows binary32.
    var context = open_max_gpu_device_context()
    var maximum = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    var prediction = _upload_fp32(context, [maximum])
    var target = _upload_fp32(context, [-maximum])
    var loss = context.enqueue_create_buffer[DType.float32](1)
    var status = _zero_status(context)
    # When: Finite-checked loss evaluation produces a nonfinite scalar store.
    enqueue_max_gpu_mean_squared_error[DType.float32](
        context, prediction, target, loss, status, 1
    )
    enqueue_max_gpu_finite_scan[DType.float32](context, loss, 1, status, 12)
    # Then: The status prevents that scalar from becoming a valid result.
    assert_equal(_read_status(context, status), Int32(12))


def test_should_refuse_before_logit_access_when_class_index_is_out_of_range() raises:
    # Given: One output-width boundary class index.
    var context = open_max_gpu_device_context()
    var logits = _upload_fp32(context, [0, 1])
    var class_index = _upload_uint32(context, [UInt32(2)])
    var exponentials = context.enqueue_create_buffer[DType.float32](2)
    var probability = context.enqueue_create_buffer[DType.float32](2)
    var row_loss = context.enqueue_create_buffer[DType.float32](1)
    var status = _zero_status(context)
    # When: The ordered validator precedes the otherwise unsafe softmax row.
    enqueue_max_gpu_validate_class_indices(
        context, class_index, status, 1, 2, 13
    )
    enqueue_max_gpu_softmax_cross_entropy_rows[DType.float32](
        context,
        logits,
        class_index,
        exponentials,
        probability,
        row_loss,
        status,
        1,
        2,
        _thread_count(),
    )
    # Then: The typed internal status is retained without unsafe indexed access.
    assert_equal(_read_status(context, status), Int32(13))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
